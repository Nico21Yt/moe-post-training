import json
import math
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import torch

from phase0.accumulator import SufficientStatistics, collect_batch
from phase0.config import load_config
from phase0.data import (adapt_arc, adapt_gsm8k, adapt_medmcqa, adapt_mmlu,
                         stratified_indices, validate_normalized)
from phase0.identity import (build_artifact_hashes, ensure_immutable_run_metadata,
                             digest_json, validate_artifact_hashes, validate_resolved_model_commit)
from phase0.io_utils import write_csv, write_parquet
from phase0.metrics import (effective_experts, entropy, jsd_base2, load_gini,
                            normalized_entropy, red, rlc)
from phase0.prompting import render_example
from phase0.reference_data import extract_reference_text, extract_source_locator
from phase0.reporting import make_rows
from phase0.runner import reference_tokenized_ids
from phase0.resume import validate_target_outputs
from phase0.schemas import PER_EXPERT_COLUMNS, PER_LAYER_COLUMNS, validate_rows
from phase0.tokenization import collate, tokenize_rendered, validate_mask_decoding
from phase0.subgroups import eligible_for_standalone_claim
from scripts.aggregate_results import aggregate_condition
from scripts.collect_dataset import needs_truncation_sensitivity, tokenize_examples


class CharTokenizer:
    is_fast = True
    pad_token_id = 0
    eos_token_id = 2
    num_special_tokens_to_add = lambda self, pair=False: 2
    def __call__(self, text, **kwargs):
        ids = [1] + [ord(c) + 10 for c in text] + [2]
        offsets = [(0, 0)] + [(i, i + 1) for i in range(len(text))] + [(0, 0)]
        special = [1] + [0] * len(text) + [1]
        out = {"input_ids": ids}
        if kwargs.get("return_offsets_mapping"): out["offset_mapping"] = offsets
        if kwargs.get("return_special_tokens_mask"): out["special_tokens_mask"] = special
        return out
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i - 10) for i in ids if i not in {0, 1, 2})
    def build_inputs_with_special_tokens(self, ids): return [1] + list(ids) + [2]
    def get_special_tokens_mask(self, ids, already_has_special_tokens=False): return [1] + [0] * len(ids) + [1]


class AdapterTests(unittest.TestCase):
    def test_gsm8k(self):
        x=adapt_gsm8k({"question":"  What? ","answer":"reason\n#### 42 "},3)
        self.assertEqual(x["short_answer"],"42"); self.assertEqual(x["full_answer"],"reason\n#### 42 ")
        with self.assertRaises(ValueError): adapt_gsm8k({"question":"x","answer":"42"},0)
    def test_medmcqa_hf_classlabel_all_four_values(self):
        base={"question":"q","opa":"a","opb":"b","opc":"c","opd":"d","exp":"e","subject_name":"s","topic_name":"t"}
        for cop,label in enumerate("ABCD"):
            x=adapt_medmcqa({**base,"cop":cop},cop); self.assertEqual(x["correct_label"],label); validate_normalized(x)
        for invalid in (-1,4):
            with self.assertRaises(ValueError): adapt_medmcqa({**base,"cop":invalid},0)
    def test_mmlu(self):
        for answer,label in enumerate("ABCD"):
            x=adapt_mmlu({"question":"q","choices":["a","b","c","d"],"answer":answer,"subject":"s"},0)
            self.assertEqual(x["correct_label"],label); validate_normalized(x)
    def test_arc_arbitrary_labels(self):
        x=adapt_arc({"id":"x","question":"q","choices":{"label":["1","2","3"],"text":["x","y","z"]},"answerKey":"2"},0)
        self.assertEqual(x["correct_label"],"B"); validate_normalized(x)
    def test_stratification_exact_deterministic(self):
        strata=["a"]*70+["b"]*20+["c"]*10
        self.assertEqual(stratified_indices(strata,37,42),stratified_indices(strata,37,42))
        self.assertEqual(len(stratified_indices(strata,37,42)),37)


class ReferenceIdentityTests(unittest.TestCase):
    def test_heterogeneous_nested_text_fields(self):
        self.assertEqual(extract_reference_text({"doc":{"body":"hello"}}),("hello","doc.body"))
        self.assertEqual(extract_reference_text({"metadata":{"x":1},"content":"world"}),("world","content"))
        self.assertEqual(extract_source_locator({"metadata":{"document_id":"stable-7"}}),"metadata.document_id=stable-7")
        with self.assertRaises(ValueError): extract_reference_text({"tokens":[1,2]})
    def test_cached_token_ids_are_not_decode_retokenized(self):
        tok=CharTokenizer(); records=[{"content_token_ids":[101,102,103]}]
        item=reference_tokenized_ids(records,tok)[0]
        self.assertEqual(item.input_ids,[1,101,102,103,2]); self.assertEqual(sum(item.prompt_content_mask),3)
        self.assertTrue(item.answer_preserved)
    def test_immutable_run_identity_and_model_commit(self):
        cfg=load_config("configs/phase0.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            first=ensure_immutable_run_metadata(Path(tmp),cfg); second=ensure_immutable_run_metadata(Path(tmp),cfg)
            self.assertEqual(first,second); self.assertEqual(validate_resolved_model_commit(cfg,cfg["model"]["revision"]),cfg["model"]["revision"])
            with self.assertRaises(RuntimeError): validate_resolved_model_commit(cfg,"0"*40)
    def test_artifact_digest_detects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p=root/"x"; p.write_text("first"); hashes=build_artifact_hashes([p])
            validate_artifact_hashes(root,hashes); p.write_text("changed")
            with self.assertRaises(RuntimeError): validate_artifact_hashes(root,hashes)
    def test_target_resume_validates_schema_shapes_and_hashes(self):
        cfg={"run":{"id":"x"},"model":{"name":"m","revision":"a"*40,"max_length":8},
             "data":{"datasets":{"mmlu":{"revision":"b"*40}}},
             "routing":{"num_layers":2,"num_experts":4,"rlc_min_assignments":1,"rlc_min_experts":2}}
        stats=SufficientStatistics(*[np.ones((2,4)) for _ in range(6)],answer_loss_sum=4,answer_token_count=2,prompt_token_count=2)
        rows,experts=make_rows(cfg,"mmlu","all",42,"short",2,0,stats,stats,"global","ref",np.array([1.,3.]),8)
        rows2,_=make_rows(cfg,"mmlu","all",42,"short",2,0,stats,stats,"length_matched","ref",np.array([1.,3.]),8)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); write_csv(out/"per_layer.csv",rows+rows2); write_parquet(out/"per_expert.parquet",experts)
            write_parquet(out/"per_example.parquet",[{"raw_source_index":0,"example_id":"0","example_answer_nll":1.,"truncated":False},
                                                       {"raw_source_index":1,"example_id":"1","example_answer_nll":3.,"truncated":False}])
            arrays={key:np.ones((2,2,4)) for key in ("prompt_hard_count","answer_hard_count","answer_hard_loss_sum","answer_soft_loss_sum")}
            arrays.update({key:np.full((2,2,4),0.25) for key in ("prompt_soft_mass","answer_soft_mass")})
            np.savez_compressed(out/"per_example_stats.npz",**arrays,answer_loss_sum=np.ones(2),answer_token_count=np.ones(2),prompt_token_count=np.ones(2),subjects=np.array(["s","s"]))
            for name in ("normalized_examples.jsonl", "selected_normalized_examples.jsonl",
                         "debug_prompts.jsonl", "truncation_events.jsonl"):
                (out/name).write_text("{}\n")
            (out/"summary.json").write_text("{}\n")
            paths=[out/x for x in ("per_layer.csv","per_expert.parquet","per_example.parquet","per_example_stats.npz",
                                    "normalized_examples.jsonl","selected_normalized_examples.jsonl",
                                    "debug_prompts.jsonl","truncation_events.jsonl","summary.json")]
            expected={"run_id":"x","config_sha256":"c","model_commit":"a"*40,"dataset_revision":"b"*40,
                "reference_identity":"ref","selected_sample_ids_sha256":"sel",
                "included_sample_ids_sha256":digest_json(["0:0","1:1"]),
                "requested_examples":2,"num_included_examples":2,"answer_mode":"short","max_length":8,"num_layers":2,"num_experts":4}
            marker={**expected,"schema_version":"phase0.v2","artifact_sha256":build_artifact_hashes(paths)}
            self.assertTrue(validate_target_outputs(out,marker,expected))
            (out/"per_layer.csv").write_text("corrupt")
            with self.assertRaises(RuntimeError): validate_target_outputs(out,marker,expected)


class MaskTruncationTests(unittest.TestCase):
    def example(self): return adapt_mmlu({"question":"Why?","choices":["x","y","z","w"],"answer":2,"subject":"s"},0)
    def test_masks_decode_and_padding(self):
        tok=CharTokenizer(); rendered=render_example(self.example()); item=tokenize_rendered(rendered,tok,512)
        validate_mask_decoding(rendered,item,tok)
        self.assertTrue(any(item.answer_mask)); self.assertFalse(any(a and s for a,s in zip(item.answer_mask,item.special_token_mask)))
        batch=collate([item,item],tok.pad_token_id); self.assertFalse(batch["answer_mask"][batch["attention_mask"]==0].any())
    def test_padding_length_invariance(self):
        tok=CharTokenizer(); a=tokenize_rendered(render_example(self.example()),tok,512)
        long_ex=self.example(); long_ex["question"] *= 3; b=tokenize_rendered(render_example(long_ex),tok,512)
        alone=collate([a],0); together=collate([a,b],0); n=len(a.input_ids)
        for key in ("input_ids","template_mask","prompt_content_mask","answer_mask","content_mask"):
            np.testing.assert_array_equal(alone[key][0,:n],together[key][0,:n])
    def test_per_example_nonfatal_exclusion_and_sensitivity_trigger(self):
        tok=CharTokenizer(); normal=self.example(); oversized=self.example(); oversized["short_answer"]="A"*200
        included,_,items,events=tokenize_examples([normal,oversized],"short",tok,80)
        self.assertEqual(len(included),1); self.assertEqual([x["status"] for x in events],["included","excluded"])
        self.assertTrue(needs_truncation_sensitivity(events,2))
        self.assertFalse(needs_truncation_sensitivity([{"status":"included"}]*100,100))
    def test_truncation_records_removed_prefix(self):
        tok=CharTokenizer(); ex=self.example(); ex["question"]="q"*200
        item=tokenize_rendered(render_example(ex),tok,80)
        self.assertTrue(item.truncated); self.assertGreater(item.removed_prefix_tokens,0); self.assertTrue(item.answer_preserved)
        self.assertEqual(len(item.removed_prefix_token_ids), item.removed_prefix_tokens)


class ProductionRoutingTests(unittest.TestCase):
    def synthetic(self, seq=5):
        input_ids=torch.tensor([[0,1,2,3,4]])
        attention=torch.ones_like(input_ids); prompt=torch.tensor([[0,1,1,0,0]],dtype=torch.bool)
        answer=torch.tensor([[0,0,0,1,1]],dtype=torch.bool)
        logits=torch.zeros((1,seq,6),dtype=torch.float32)
        router=torch.full((1,seq,4),-10.0)
        pairs=[(0,1),(0,2),(0,1),(1,2),(2,3)]
        for pos,(a,b) in enumerate(pairs): router[0,pos,a]=4; router[0,pos,b]=3
        return logits,[router.clone(),router.clone()],input_ids,attention,prompt,answer
    def test_collect_batch_causal_alignment_and_known_assignments(self):
        args=self.synthetic(); stats=collect_batch(*args,top_k=2,num_experts=4)
        # Answer positions 3,4 must use router positions 2,3: {0,1} and {1,2}.
        np.testing.assert_array_equal(stats.answer_hard_count[0],[1,2,1,0])
        self.assertFalse(np.array_equal(stats.answer_hard_count[0],[0,1,2,1]))
        np.testing.assert_allclose(stats.answer_hard_loss_sum[0],np.array([1,2,1,0])*math.log(6),rtol=1e-6)
        self.assertEqual(stats.prompt_hard_count.sum(axis=1).tolist(),[4,4])
        np.testing.assert_allclose(stats.prompt_soft_mass.sum(axis=1),[2,2],atol=1e-6)
    def test_production_padding_invariance(self):
        base=self.synthetic(); first=collect_batch(*base,top_k=2,num_experts=4)
        logits,routers,ids,attn,prompt,answer=base
        pad=2
        padded_ids=torch.nn.functional.pad(ids,(0,pad)); padded_attn=torch.nn.functional.pad(attn,(0,pad))
        padded_prompt=torch.nn.functional.pad(prompt,(0,pad)); padded_answer=torch.nn.functional.pad(answer,(0,pad))
        padded_logits=torch.nn.functional.pad(logits,(0,0,0,pad)); padded_routers=[torch.nn.functional.pad(x,(0,0,0,pad)) for x in routers]
        second=collect_batch(padded_logits,padded_routers,padded_ids,padded_attn,padded_prompt,padded_answer,2,4)
        for name in ("prompt_hard_count","prompt_soft_mass","answer_hard_count","answer_hard_loss_sum","answer_soft_mass","answer_soft_loss_sum"):
            np.testing.assert_allclose(getattr(first,name),getattr(second,name),rtol=0,atol=0)
    def test_repeated_run_determinism(self):
        args=self.synthetic(); one=collect_batch(*args,top_k=2,num_experts=4); two=collect_batch(*args,top_k=2,num_experts=4)
        for name in ("prompt_hard_count","prompt_soft_mass","answer_hard_count","answer_hard_loss_sum","answer_soft_mass","answer_soft_loss_sum"):
            np.testing.assert_array_equal(getattr(one,name),getattr(two,name))


class MetricAggregationSchemaTests(unittest.TestCase):
    def test_small_subgroups_are_retained_but_ineligible(self):
        self.assertFalse(eligible_for_standalone_claim(19,20)); self.assertTrue(eligible_for_standalone_claim(20,20))
    def test_metrics(self):
        u=np.ones(64); p=np.r_[1.,np.zeros(63)]
        self.assertAlmostEqual(normalized_entropy(u),1); self.assertAlmostEqual(entropy(p),0)
        self.assertAlmostEqual(effective_experts(u),64); self.assertAlmostEqual(effective_experts(p),1); self.assertAlmostEqual(load_gini(u),0)
        self.assertAlmostEqual(red(2,2)[0],0,places=10); self.assertGreater(red(1,2)[0],0); self.assertLess(red(3,2)[0],0)
        self.assertEqual(jsd_base2([1,0],[1,0]),0); self.assertAlmostEqual(jsd_base2([1,0],[0,1]),1)
    def test_rlc_diagnostics_and_constant_warning(self):
        counts=np.arange(20,32,dtype=float); inc=counts*np.arange(1,13)
        result=rlc(counts,inc); self.assertAlmostEqual(result["pearson"],1); self.assertEqual(result["num_excluded_experts"],0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); constant=rlc(np.ones(12)*20,np.ones(12)*40)
        self.assertTrue(math.isnan(constant["pearson"])); self.assertIn("constant_input",constant["warning"])
    def test_reporting_nll_and_complete_schema(self):
        cfg={"run":{"id":"x"},"model":{"name":"m","revision":"a"*40,"max_length":8},
             "data":{"datasets":{"mmlu":{"revision":"b"*40}}},
             "routing":{"num_layers":2,"num_experts":4,"rlc_min_assignments":1,"rlc_min_experts":2}}
        arrays=[np.ones((2,4),dtype=float) for _ in range(6)]
        stats=SufficientStatistics(*arrays,answer_loss_sum=9,answer_token_count=3,prompt_token_count=4)
        rows,experts=make_rows(cfg,"mmlu","all",42,"short",2,0,stats,stats,"global","ref",np.array([1.,3.]),8)
        self.assertEqual(rows[0]["corpus_token_weighted_answer_nll"],3)
        self.assertEqual(rows[0]["mean_example_answer_nll"],2); self.assertEqual(rows[0]["median_example_answer_nll"],2)
        validate_rows(rows,PER_LAYER_COLUMNS); validate_rows(experts,PER_EXPERT_COLUMNS)
        with self.assertRaises(ValueError): validate_rows([{**rows[0],"unexpected":1}],PER_LAYER_COLUMNS)
    def test_full_aggregate_fields(self):
        cfg=load_config("configs/phase0.yaml"); stats=SufficientStatistics.zeros(16,64)
        for name in ("prompt_hard_count","prompt_soft_mass","answer_hard_count"):
            getattr(stats,name)[:]=20
        stats.answer_hard_loss_sum[:]=40; stats.answer_soft_mass[:]=20; stats.answer_soft_loss_sum[:]=40
        stats.answer_loss_sum=100; stats.answer_token_count=50; stats.prompt_token_count=160
        rows,_=make_rows(cfg,"mmlu","all",42,"short",10,0,stats,stats,"global","ref",np.arange(1,11),512)
        aggregate=aggregate_condition(__import__("pandas").DataFrame(rows))
        required={"red_hard_top6_layer_ids","red_soft_top6_mean","ead_soft_depth_weighted",
                  "rlc_hard_spearman_layer_argmax","rlc_hard_weighted_pearson_valid_layer_mean",
                  "mean_excluded_experts_hard","hard_soft_ead_depth_difference"}
        self.assertFalse(required.difference(aggregate.index))

if __name__ == "__main__": unittest.main()
