#!/usr/bin/env python
from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from phase0.config import load_config, results_root

def save(path): plt.tight_layout(); plt.savefig(path,dpi=180,bbox_inches="tight"); plt.close()
def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--results-dir"); a=ap.parse_args()
 cfg=load_config(a.config); root=Path(a.results_dir) if a.results_dir else results_root(cfg); out=root/"summary"/"figures"; out.mkdir(parents=True,exist_ok=True)
 layers=pd.concat([pd.read_csv(x) for x in root.glob("*/seed_*/*/per_layer.csv")],ignore_index=True)
 primary=layers[(layers.answer_mode=="short")&(layers.reference_mode=="global")]
 for col,name in [("red_hard_raw","01_layer_red"),("ead_hard","02_layer_ead")]:
  sns.lineplot(data=primary,x="layer_index_one_based",y=col,hue="dataset",errorbar="sd",marker="o"); save(out/f"{name}.png")
 long=primary.melt(id_vars=["dataset","seed","layer_index_one_based"],value_vars=["rlc_hard_pearson","rlc_hard_spearman"],var_name="variant",value_name="RLC")
 sns.lineplot(data=long,x="layer_index_one_based",y="RLC",hue="dataset",style="variant",errorbar="sd"); save(out/"03_layer_rlc.png")
 experts=pd.concat([pd.read_parquet(x) for x in root.glob("*/seed_42/short/per_expert.parquet")],ignore_index=True)
 for dataset,g in experts.groupby("dataset"):
  p=g.pivot_table(index="layer",columns="expert",values="prompt_hard_load_fraction",aggfunc="mean"); sns.heatmap(p,cmap="viridis"); plt.title(dataset); save(out/f"04_expert_load_{dataset}.png")
 ref=pd.read_parquet(root/"reference"/"global_per_expert.parquet")
 for dataset,g in experts.groupby("dataset"):
  merged=g.merge(ref,on=["layer","expert"]); merged["difference"]=merged.prompt_hard_load_fraction-merged.hard_load_fraction
  p=merged.pivot_table(index="layer",columns="expert",values="difference",aggfunc="mean"); sns.heatmap(p,cmap="coolwarm",center=0); plt.title(dataset); save(out/f"05_load_difference_{dataset}.png")
 sns.lineplot(data=primary,x="layer_index_one_based",y="effective_experts_hard",hue="dataset",errorbar="sd"); save(out/"06_effective_experts.png")
 comp=pd.read_csv(root/"summary"/"dataset_comparison.csv"); cp=comp[(comp.answer_mode=="short")&(comp.reference_mode=="global")]
 cp.melt(id_vars="dataset",value_vars=["red_hard_top6_mean","ead_hard_depth_weighted","rlc_hard_pearson_valid_layer_mean"]).pipe(lambda d:sns.pointplot(data=d,x="variable",y="value",hue="dataset",errorbar=("ci",95))); plt.xticks(rotation=20); save(out/"07_dataset_metrics.png")
 subgroup=pd.read_csv(root/"summary"/"subgroup_comparison.csv")
 for dataset,num in [("mmlu","08"),("medmcqa","09")]:
  g=subgroup[subgroup.dataset==dataset]
  if len(g): sns.boxplot(data=g,x="red_hard_top6_mean")
  else: plt.text(.5,.5,"Insufficient subjects in this stage",ha="center",va="center"); plt.xlim(0,1); plt.ylim(0,1)
  plt.title(f"{dataset} subject distribution"); save(out/f"{num}_{dataset}_subjects.png")
 fig,axes=plt.subplots(1,3,figsize=(15,4))
 for ax,x,y,title in [(axes[0],"red_hard_raw","red_soft_raw","RED"),(axes[1],"ead_hard","ead_soft","EAD"),(axes[2],"rlc_hard_pearson","rlc_soft_pearson","RLC")]:
  sns.scatterplot(data=primary,x=x,y=y,hue="dataset",ax=ax,legend=(ax is axes[0])); ax.set_title(title)
 save(out/"10_hard_vs_soft.png")
 glob=layers[layers.reference_mode=="global"]; match=layers[layers.reference_mode=="length_matched"]
 paired=glob.merge(match,on=["dataset","seed","answer_mode","layer_index_one_based"],suffixes=("_global","_matched")); sns.scatterplot(data=paired,x="ead_hard_global",y="ead_hard_matched",hue="dataset"); save(out/"11_global_vs_length_matched.png")
 corr=pd.read_csv(root/"summary"/"dataset_comparison.csv").select_dtypes("number").corr(); sns.heatmap(corr,cmap="coolwarm",center=0); save(out/"12_metric_correlation.png")
if __name__=="__main__": main()
