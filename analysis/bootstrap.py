"""Paired user-cluster bootstrap of already-trained prediction differences."""
import numpy as np

from .base import PROJECT, METHODS, OUT, atomic_json, log, now, read


def main():
    protocol = read(PROJECT / "configs/analysis_protocol.json")["bootstrap"]
    methods = [name for name in METHODS if name != "muse"]
    stored = {name:np.load(OUT / f"user_stats_{name}.npz") for name in METHODS}
    muse = stored["muse"]
    denominator = muse["denominator"]
    for method in methods:
        assert np.array_equal(stored[method]["uid"],muse["uid"])
        assert np.array_equal(stored[method]["denominator"],denominator)
    differences = np.stack([muse["contribution"]-stored[name]["contribution"] for name in methods],axis=1)
    observed = differences.sum(0)/denominator.sum()
    rng = np.random.default_rng(protocol["rng_seed"])
    replicates = np.empty((protocol["replicates"],len(methods)),dtype=np.float64)
    for index in range(len(replicates)):
        draw = rng.integers(0,len(denominator),size=len(denominator),dtype=np.int32)
        total = denominator[draw].sum()
        assert total > 0
        replicates[index] = differences[draw].sum(0)/total
        if (index+1)%100 == 0:
            log("paired_user_bootstrap",replicates=index+1,total=len(replicates),resampled_users=len(denominator))
    np.save(OUT / "paired_user_bootstrap_draws.npy",replicates)
    result = {"completed_at":now(),"protocol":protocol,"resampled_users":len(denominator),"valid_users":int((denominator>0).sum()),"comparisons":[]}
    for index,name in enumerate(methods):
        interval = np.quantile(replicates[:,index],[.025,.975])
        simultaneous = np.quantile(replicates[:,index],[.00625,.99375])
        result["comparisons"].append({"baseline":name,"gauc_difference":float(observed[index]),"ci95":interval.tolist(),
                                      "bonferroni_ci98_75":simultaneous.tolist(),"bootstrap_standard_error":float(replicates[:,index].std(ddof=1))})
    result["limitations"] = "Conditional paired user uncertainty on fixed predictions; does not measure training seed variability or remove implementation/fairness differences. Four comparisons are predeclared."
    atomic_json(OUT / "bootstrap_results.json",result)
    log("bootstrap_complete")


if __name__ == "__main__":
    main()
