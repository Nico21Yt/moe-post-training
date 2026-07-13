#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from phase0.config import load_config, results_root
from phase0.io_utils import atomic_json
from phase0.metrics import exploratory_composites
from phase0.reporting import make_rows, stats_from_per_example
from phase0.subgroups import eligible_for_standalone_claim


def ci(values, seed=20260713):
    x = np.asarray(values, dtype=float); x = x[np.isfinite(x)]
    if not len(x): return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(10000, len(x)), replace=True).mean(1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def _curve_aggregate(group, column, prefix, top_red=False, depth=False):
    ordered = group.sort_values("layer_index_one_based")
    values = ordered[column]
    valid = values.dropna()
    result = {f"{prefix}_all_layer_mean": valid.mean(), f"{prefix}_max": valid.max() if len(valid) else math.nan,
              f"{prefix}_layer_argmax": (int(ordered.loc[values.idxmax(), "layer_index_one_based"])
                                          if len(valid) else None)}
    if top_red:
        top = ordered.nlargest(math.ceil(len(ordered) / 3), column)
        result[f"{prefix}_top6_mean"] = top[column].mean()
        result[f"{prefix}_top6_layer_ids"] = json.dumps([int(x) for x in top.layer_index_one_based])
        result[f"{prefix}_top6_clipped_mean"] = top[column.replace("_raw", "_clipped")].mean()
    if depth:
        weights = np.arange(1, len(ordered) + 1, dtype=float); weights /= weights.sum()
        result[f"{prefix}_depth_weighted"] = float(np.sum(ordered[column].to_numpy() * weights))
    return result


def _rlc_aggregate(group, column, prefix):
    ordered = group.sort_values("layer_index_one_based"); values = ordered[column]; valid = values.dropna()
    return {f"{prefix}_valid_layer_mean": valid.mean(), f"{prefix}_valid_layer_median": valid.median(),
            f"{prefix}_max": valid.max() if len(valid) else math.nan,
            f"{prefix}_layer_argmax": (int(ordered.loc[values.idxmax(), "layer_index_one_based"])
                                       if len(valid) else None),
            f"{prefix}_num_valid_layers": int(valid.size)}


def aggregate_condition(group):
    row = {}
    row.update(_curve_aggregate(group, "red_hard_raw", "red_hard", top_red=True))
    row.update(_curve_aggregate(group, "red_soft_raw", "red_soft", top_red=True))
    row.update(_curve_aggregate(group, "ead_hard", "ead_hard", depth=True))
    row.update(_curve_aggregate(group, "ead_soft", "ead_soft", depth=True))
    row.update(_rlc_aggregate(group, "rlc_hard_pearson", "rlc_hard_pearson"))
    row.update(_rlc_aggregate(group, "rlc_hard_spearman", "rlc_hard_spearman"))
    row.update(_rlc_aggregate(group, "rlc_hard_weighted_pearson", "rlc_hard_weighted_pearson"))
    row.update(_rlc_aggregate(group, "rlc_soft_pearson", "rlc_soft_pearson"))
    row.update({
        "hard_soft_red_top6_difference": row["red_hard_top6_mean"] - row["red_soft_top6_mean"],
        "hard_soft_ead_depth_difference": row["ead_hard_depth_weighted"] - row["ead_soft_depth_weighted"],
        "hard_soft_rlc_pearson_difference": row["rlc_hard_pearson_valid_layer_mean"] - row["rlc_soft_pearson_valid_layer_mean"],
        "min_assignment_count_hard": group["min_assignment_count_hard"].min(),
        "median_assignment_count_hard": group["median_assignment_count_hard"].median(),
        "mean_excluded_experts_hard": group["num_excluded_experts_hard"].mean(),
        "min_assignment_mass_soft": group["min_assignment_mass_soft"].min(),
        "median_assignment_mass_soft": group["median_assignment_mass_soft"].median(),
        "mean_excluded_experts_soft": group["num_excluded_experts_soft"].mean(),
        "corpus_token_weighted_answer_nll": group["corpus_token_weighted_answer_nll"].iloc[0],
        "mean_example_answer_nll": group["mean_example_answer_nll"].iloc[0],
        "std_example_answer_nll": group["std_example_answer_nll"].iloc[0],
        "median_example_answer_nll": group["median_example_answer_nll"].iloc[0],
        "mean_normalized_entropy_hard": group["hard_entropy_target_normalized"].mean(),
        "mean_normalized_entropy_soft": group["soft_entropy_target"].mean() / math.log(64),
        "max_expert_load_hard": group["max_load_hard"].mean(), "max_expert_load_soft": group["max_load_soft"].mean(),
        "load_cv_hard": group["load_cv_hard"].mean(), "load_cv_soft": group["load_cv_soft"].mean(),
        "effective_num_experts_hard": group["effective_experts_hard"].mean(),
        "effective_num_experts_soft": group["effective_experts_soft"].mean(),
    })
    row.update(exploratory_composites(row["red_hard_top6_clipped_mean"], row["ead_hard_depth_weighted"],
                                      row["rlc_hard_pearson_valid_layer_mean"]))
    return pd.Series(row)


def write_observation_report(root: Path, comparison: pd.DataFrame, subgroup: pd.DataFrame) -> None:
    path = root / "summary" / "observation_report.md"
    primary = comparison[(comparison.answer_mode == "short") & (comparison.reference_mode == "global")]
    lines = ["# Phase-0 observation report", "", "Generated from frozen-model observational outputs.", "",
             "No EPMI threshold is selected and no claim about the causal value of expert creation is made.", "",
             "## Completed conditions", "", f"Conditions aggregated: {len(comparison)}", "",
             "## Primary dataset summaries", ""]
    columns = ["dataset", "seed", "red_hard_top6_mean", "ead_hard_depth_weighted",
               "rlc_hard_pearson_valid_layer_mean", "mean_example_answer_nll"]
    if len(primary):
        lines += ["```csv", primary[columns].to_csv(index=False).strip(), "```"]
    else:
        lines.append("No primary conditions available.")
    lines += ["", "## Subgroup coverage", "",
              f"Raw subject-condition rows: {len(subgroup)}. Small subjects are retained and marked ineligible for standalone claims.", "",
              "## Interpretation boundary", "",
              "Review seed stability, reference sensitivity, answer-format sensitivity, warnings, and baseline correlations before deciding whether measurements are reliable enough for later ECI experiments."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--results-dir")
    args=ap.parse_args(); cfg=load_config(args.config); root=Path(args.results_dir) if args.results_dir else results_root(cfg)
    files=sorted(root.glob("*/seed_*/*/per_layer.csv"))
    if not files: raise RuntimeError(f"No target per_layer.csv files under {root}")
    layers=pd.concat([pd.read_csv(x) for x in files], ignore_index=True)
    keys=["run_id","dataset","seed","answer_mode","reference_mode"]
    comparison=layers.groupby(keys,dropna=False).apply(aggregate_condition).reset_index()
    example_frames=[]
    for file in root.glob("*/seed_*/*/per_example.parquet"):
        example_frames.append(pd.read_parquet(file))
    if example_frames:
        ex=pd.concat(example_frames, ignore_index=True)
        simple=ex.groupby(["dataset","seed","answer_mode"]).agg(
            mean_example_answer_nll_check=("example_answer_nll","mean"),
            std_example_answer_nll_check=("example_answer_nll","std"),
            median_example_answer_nll_check=("example_answer_nll","median"),
            mean_prompt_length=("prompt_token_count","mean"), mean_answer_length=("answer_token_count","mean")).reset_index()
        comparison=comparison.merge(simple,on=["dataset","seed","answer_mode"],how="left")
        for metric in ("mean", "std", "median"):
            if not np.allclose(comparison[f"{metric}_example_answer_nll"], comparison[f"{metric}_example_answer_nll_check"],
                               equal_nan=True, atol=1e-10):
                raise RuntimeError(f"Per-example NLL consistency check failed for {metric}")
            comparison.drop(columns=f"{metric}_example_answer_nll_check", inplace=True)
    summaries=[]
    for file in root.glob("*/seed_*/*/summary.json"):
        value=json.loads(file.read_text())
        summaries.append({key:value.get(key) for key in ("dataset","seed","answer_mode","truncation_rate",
            "exclusion_rate","truncation_or_exclusion_rate")})
    if summaries:
        comparison=comparison.merge(pd.DataFrame(summaries),on=["dataset","seed","answer_mode"],how="left")
    summary=root/"summary"; summary.mkdir(parents=True,exist_ok=True)
    comparison.to_csv(summary/"dataset_comparison.csv",index=False)
    metric_columns=[c for c in comparison.columns if any(c.startswith(prefix) for prefix in
        ("red_", "ead_", "rlc_", "hard_soft_", "corpus_", "mean_example_", "std_example_", "median_example_",
         "mean_prompt_", "mean_answer_", "truncation_", "mean_normalized_", "max_expert_", "load_cv_",
         "effective_num_", "epmi_"))]
    stable=[]
    for key,g in comparison.groupby(["dataset","answer_mode","reference_mode"]):
        for metric in metric_columns:
            if not pd.api.types.is_numeric_dtype(g[metric]): continue
            values=g[metric].dropna().to_numpy(); low,high=ci(values); mean=values.mean() if len(values) else math.nan
            stable.append({"dataset":key[0],"answer_mode":key[1],"reference_mode":key[2],"metric":metric,
                "mean":mean,"std":values.std(ddof=1) if len(values)>1 else math.nan,"min":values.min() if len(values) else math.nan,
                "max":values.max() if len(values) else math.nan,"bootstrap_ci_95_low":low,"bootstrap_ci_95_high":high,
                "coefficient_of_variation":values.std(ddof=1)/abs(mean) if len(values)>1 and abs(mean)>=.05 else math.nan})
    pd.DataFrame(stable).to_csv(summary/"seed_stability.csv",index=False)
    correlation_features=[c for c in metric_columns if pd.api.types.is_numeric_dtype(comparison[c])]
    comparison[correlation_features].corr(method="pearson").to_csv(summary/"metric_correlations.csv")
    comparison[["dataset","seed","answer_mode","reference_mode","red_hard_top6_mean","red_soft_top6_mean",
                "ead_hard_depth_weighted","ead_soft_depth_weighted","rlc_hard_pearson_valid_layer_mean",
                "rlc_soft_pearson_valid_layer_mean","hard_soft_red_top6_difference",
                "hard_soft_ead_depth_difference","hard_soft_rlc_pearson_difference"]].to_csv(
                    summary/"hard_soft_comparison.csv",index=False)
    global_comp=comparison[comparison.reference_mode=="global"]
    matched_comp=comparison[comparison.reference_mode=="length_matched"]
    global_comp.merge(matched_comp,on=["run_id","dataset","seed","answer_mode"],suffixes=("_global","_length_matched")).to_csv(
        summary/"reference_sensitivity.csv",index=False)
    layer_stability=[]
    for key,g in layers.groupby(["dataset","answer_mode","reference_mode"]):
        for metric in ["red_hard_raw","red_soft_raw","ead_hard","ead_soft","rlc_hard_pearson","rlc_hard_spearman"]:
            pivot=g.pivot(index="layer_index_one_based",columns="seed",values=metric)
            corr=pivot.corr(method="spearman").to_numpy(); tri=corr[np.triu_indices_from(corr,1)]
            complete=pivot.dropna(axis=0,how="any"); signs=np.sign(complete.to_numpy())
            fraction=float(np.all(signs==signs[:,[0]],axis=1).mean()) if len(complete) else math.nan
            layer_stability.append({"dataset":key[0],"answer_mode":key[1],"reference_mode":key[2],"metric":metric,
                "mean_pairwise_layer_profile_spearman":np.nanmean(tri),"fraction_complete_layers_sign_consistent":fraction,
                "num_complete_layers":len(complete)})
    pd.DataFrame(layer_stability).to_csv(summary/"layer_profile_stability.csv",index=False)
    layer_metrics=["red_hard_raw","red_soft_raw","ead_hard","ead_soft","rlc_hard_pearson","rlc_hard_spearman","rlc_hard_weighted_pearson","rlc_soft_pearson"]
    per_layer=layers.groupby(["dataset","answer_mode","reference_mode","layer_index_one_based"])[layer_metrics].agg(["mean","std","min","max"]).reset_index()
    per_layer.columns=["_".join(x).rstrip("_") for x in per_layer.columns]; per_layer.to_csv(summary/"per_layer_stability.csv",index=False)
    primary_comp=comparison[(comparison.answer_mode=="short")&(comparison.reference_mode=="global")]
    ranking=[]
    for metric in ["red_hard_top6_mean","ead_hard_depth_weighted","rlc_hard_pearson_valid_layer_mean"]:
        rank_table=primary_comp.pivot(index="dataset",columns="seed",values=metric).rank(axis=0); corr=rank_table.corr(method="spearman")
        for i,s1 in enumerate(corr.columns):
            for s2 in corr.columns[i+1:]: ranking.append({"metric":metric,"seed_a":s1,"seed_b":s2,"dataset_rank_spearman":corr.loc[s1,s2]})
    pd.DataFrame(ranking).to_csv(summary/"dataset_ranking_consistency.csv",index=False)
    with np.load(root/"reference"/"per_example_stats.npz") as z:
        ref_arrays={k:z[k] for k in z.files if k not in {"lengths","sample_ids"}}
    reference=stats_from_per_example(ref_arrays); subgroup=[]; subgroup_layers=[]
    reference_identity=json.loads((root/"reference"/"reference_metadata.json").read_text())["reference_identity"]
    for npz in root.glob("*/seed_*/*/per_example_stats.npz"):
        dataset=npz.parts[-4]; seed=int(npz.parts[-3].split("_")[1]); answer=npz.parts[-2]
        if dataset not in {"mmlu","medmcqa"}: continue
        with np.load(npz) as z: arrays={k:z[k] for k in z.files if k!="subjects"}; subjects=z["subjects"]
        for subject in sorted(set(subjects)):
            ids=np.flatnonzero(subjects==subject); stats=stats_from_per_example(arrays,ids)
            nll=np.divide(arrays["answer_loss_sum"][ids],arrays["answer_token_count"][ids])
            rows,_=make_rows(cfg,dataset,str(subject),seed,answer,len(ids),0,stats,reference,"global",
                             reference_identity=reference_identity,answer_nll_values=nll)
            for row in rows:
                row["subject"] = str(subject); row["eligible_for_standalone_claim"] = eligible_for_standalone_claim(len(ids),cfg["data"]["min_examples_per_subgroup"])
            subgroup_layers.extend(rows)
            agg=aggregate_condition(pd.DataFrame(rows)).to_dict()
            subgroup.append({"dataset":dataset,"subject":str(subject),"seed":seed,"answer_mode":answer,
                "num_examples":len(ids),"eligible_for_standalone_claim":eligible_for_standalone_claim(len(ids),cfg["data"]["min_examples_per_subgroup"]),**agg})
    subgroup_df=pd.DataFrame(subgroup)
    if subgroup_df.empty:
        subgroup_df=pd.DataFrame(columns=["dataset","subject","seed","answer_mode","num_examples","eligible_for_standalone_claim"])
    subgroup_df.to_csv(summary/"subgroup_comparison.csv",index=False)
    pd.DataFrame(subgroup_layers).to_csv(summary/"subgroup_per_layer.csv",index=False)
    macro=[]
    for key,g in subgroup_df.groupby(["dataset","seed","answer_mode"]):
        for scope,sg in (("all_subjects",g),("eligible_subjects",g[g.eligible_for_standalone_claim])):
            macro.append({"dataset":key[0],"seed":key[1],"answer_mode":key[2],"macro_scope":scope,
                "num_subjects":len(sg),"subject_macro_red_hard":sg.red_hard_top6_mean.mean(),
                "subject_macro_ead_hard":sg.ead_hard_depth_weighted.mean(),
                "subject_macro_rlc_pearson":sg.rlc_hard_pearson_valid_layer_mean.mean()})
    pd.DataFrame(macro).to_csv(summary/"subgroup_macro.csv",index=False)
    distribution=[]
    for key,g in subgroup_df.groupby(["dataset","answer_mode"]):
        for metric in ["red_hard_top6_mean","ead_hard_depth_weighted","rlc_hard_pearson_valid_layer_mean"]:
            x=g[metric].dropna()
            distribution.append({"dataset":key[0],"answer_mode":key[1],"metric":metric,"count":len(x),
                "mean":x.mean(),"std":x.std(),"min":x.min(),"q25":x.quantile(.25),"median":x.median(),"q75":x.quantile(.75),"max":x.max()})
    pd.DataFrame(distribution).to_csv(summary/"subgroup_distributions.csv",index=False)
    matched_files=sorted((root/"reference"/"length_matched").glob("*.csv"))
    if matched_files: pd.concat([pd.read_csv(x) for x in matched_files],ignore_index=True).to_csv(root/"reference"/"length_matched_per_layer.csv",index=False)
    truncation=[]
    for file in root.glob("*/seed_*/*/truncation_sensitivity_max_length_*/summary.json"):
        truncation.append({"path":str(file.parent),**json.loads(file.read_text())})
    pd.DataFrame(truncation).to_csv(summary/"truncation_sensitivity.csv",index=False)
    write_observation_report(root,comparison,subgroup_df)
    sample_manifests={}
    for file in sorted((root/"manifests").glob("samples_*.json")):
        sample_manifests[file.stem]=json.loads(file.read_text())
    atomic_json(root/"manifests"/"sample_indices.json",sample_manifests)
    atomic_json(summary/"aggregation_manifest.json",{"input_files":[str(x) for x in files],"num_conditions":len(comparison),
        "correlation_features":correlation_features,"num_subgroup_rows":len(subgroup_df)})

if __name__=="__main__": main()
