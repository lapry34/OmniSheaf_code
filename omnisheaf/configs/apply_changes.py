# Modified by the OmniSheaf authors from the DSHN code
# (https://github.com/EmaMule/DirectionalSheafHypergraphs, Apache License 2.0); see NOTICE.
import copy
import os
import yaml
import glob

template_folder = "configs/base"
output_folder = "configs/expanded"

# Expands every configs/base/<method>.yaml into one W&B sweep config per dataset under
# configs/expanded/ (generated, not committed): python configs/apply_changes.py
#
# Datasets that need a 24 GB card: the caps below decide how big a model the sweep is
# allowed to sample for them.
#
# Near the memory ceiling these models do not fail fast: they thrash (a cuSPARSE
# pathology; SheafHyperGNN can take 256 s/step). A thrashing
# trial burns the whole sweep's wall clock instead of crashing and freeing the slot, so
# the capacity axes are capped here to keep the sampled space trainable.
#
# The sweep only has to find a good config, so a narrower d range here costs little.
# Worst measured case, OmniPhaseSheafTransformer on roman at d=4 / width 128 / 3 layers,
# projects to ~16 GB, which leaves headroom on a 24 GB L4.
HEAVY_DATASETS = {"roman", "amazon", "questions", "dblp_ca"}
HEAVY_CAPS = {
    "MLP_hidden": {"distribution": "categorical", "values": [32, 64, 128]},
    "d": {"distribution": "int_uniform", "min": 1, "max": 4},
    "All_num_layers": {"distribution": "int_uniform", "min": 1, "max": 3},
}

# congress-bills is the memory outlier of the whole project: 734,018 node-hyperedge
# incidences, 5x dblp_ca and 8x pubmed_und, because self-loops sit on top of 83,105
# hyperedges over only 1,718 nodes. Peak training memory is close to linear in
# d * MLP_hidden * All_num_layers at ~0.034 GB per unit (measured: 384 units -> 13.2 GB,
# 512 -> 16.6 GB, 768 -> 26.2 GB, 1536 -> 47.8 GB), so a 24 GB L4 tops out near 700
# units and even HEAVY_CAPS' own corner (4 x 128 x 3) would need 48 GB.
#
# Width is the axis to give up here: the Cornell benchmark features are a one-hot of the
# node's own label, so congress-bills has 2 input features and 2 classes and is not
# capacity-limited at 64 hidden units. Capping width instead of d keeps the full stalk
# dimension range, which is the axis the paper argues about. Only the single top corner
# (d=6, width=64, 2 layers = 768 units) exceeds 24 GB; those trials crash and the search
# moves on, which is why the undirected tier sets WANDB_AGENT_DISABLE_FLAPPING.
CONGRESS_DATASETS = {"congress-bills"}
CONGRESS_CAPS = {
    "MLP_hidden": {"distribution": "categorical", "values": [32, 64]},
    "All_num_layers": {"distribution": "int_uniform", "min": 1, "max": 2},
}


def apply_heavy_caps(parameters, dataset):
    """Shrink the capacity axes for datasets that need a 24 GB GPU.

    Always returns a copy: the caller adds ``dname`` to the result, which would
    otherwise mutate the shared template and leak into every later dataset.
    """
    if dataset in CONGRESS_DATASETS:
        caps = CONGRESS_CAPS
    elif dataset in HEAVY_DATASETS:
        caps = HEAVY_CAPS
    else:
        return dict(parameters)
    parameters = copy.deepcopy(parameters)
    for key, spec in caps.items():
        if key in parameters:          # Ortho pins d>=2; do not widen it back to 1
            if key == "d" and parameters[key].get("min", 1) > spec["min"]:
                spec = {**spec, "min": parameters[key]["min"]}
            parameters[key] = spec
    return parameters

datasets = [
    "cora", "citeseer", "enroll", "EU",
    "node:500_subset-min=3_subset-max=10_N-intra=30_N-inter=10",
    "node:500_subset-min=3_subset-max=10_N-intra=30_N-inter=30",
    "node:500_subset-min=3_subset-max=10_N-intra=30_N-inter=50",
    "telegram", "cornell", "texas", "wisconsin", "chameleon", "squirrel",
    "roman", "amazon", "questions",
    "Dataset-1", "Dataset-2", "Dataset-3",
    # Undirected suite (Duta / AllSet construction). The _und suffix keeps these from
    # colliding with the directed cora/citeseer/pubmed above.
    "cora_und", "citeseer_und", "pubmed_und", "cora_ca", "dblp_ca",
    "senate-committees", "house-committees", "congress-bills",
]

def main():
    """Expand every configs/base template into one sweep config per dataset."""
    os.makedirs(output_folder, exist_ok=True)

    for template_path in glob.glob(f"{template_folder}/*.yaml"):
        with open(template_path, "r") as f:
            template = yaml.safe_load(f)

        template_base = os.path.splitext(os.path.basename(template_path))[0]

        for dataset in datasets:
            config = template.copy()
            config["name"] = f"{template['name']}_{dataset}"
            config["parameters"] = apply_heavy_caps(template["parameters"], dataset)

            config["parameters"]["dname"] = {"value": dataset}

            safe_ds_name = dataset.replace(":", "_").replace("=", "-")
            out_name = f"{template_base}_{safe_ds_name}.yaml"
            output_path = os.path.join(output_folder, out_name)

            with open(output_path, "w") as out_file:
                yaml.dump(config, out_file, sort_keys=False)

            print(f"[OK] Saved: {output_path}")



# Guarded so experiments/plan.py can import the caps without regenerating
# configs/expanded/ as a side effect.
if __name__ == "__main__":
    main()
