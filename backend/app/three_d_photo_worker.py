from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import yaml
from skimage.transform import resize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))

    # The CVPR 2020 code predates NumPy 1.24.
    np.int = int  # type: ignore[attr-defined]
    np.float = float  # type: ignore[attr-defined]
    np.bool = bool  # type: ignore[attr-defined]

    import networkx as nx

    if not hasattr(nx.Graph, "node"):
        nx.Graph.node = property(lambda self: self._node)  # type: ignore[attr-defined]
        nx.DiGraph.node = property(lambda self: self._node)  # type: ignore[attr-defined]
        nx.MultiGraph.node = property(lambda self: self._node)  # type: ignore[attr-defined]
        nx.MultiDiGraph.node = property(lambda self: self._node)  # type: ignore[attr-defined]

    from bilateral_filtering import sparse_bilateral_filtering
    from mesh import read_ply, write_ply
    from networks import Inpaint_Color_Net, Inpaint_Depth_Net, Inpaint_Edge_Net
    from utils import get_MiDaS_samples, read_MiDaS_depth

    config_path = Path(args.config).resolve()
    with config_path.open("r") as handle:
        config = yaml.safe_load(handle)

    for key in ["mesh_folder", "video_folder", "depth_folder", "src_folder"]:
        os.makedirs(config[key], exist_ok=True)

    sample_list = get_MiDaS_samples(config["src_folder"], config["depth_folder"], config, config["specific"])
    if len(sample_list) != 1:
        raise RuntimeError(f"Expected exactly one input image, found {len(sample_list)}.")

    device = torch.device("cuda:0" if torch.cuda.is_available() and config.get("gpu_ids") != "cpu" else "cpu")
    print(f"running 3D Photo Inpainting mesh worker on {device}", flush=True)

    for sample in sample_list:
        mesh_fi = os.path.join(config["mesh_folder"], sample["src_pair_name"] + ".ply")
        image = imageio.imread(sample["ref_img_fi"])

        if "npy" in config["depth_format"]:
            config["output_h"], config["output_w"] = np.load(sample["depth_fi"]).shape[:2]
        else:
            config["output_h"], config["output_w"] = imageio.imread(sample["depth_fi"]).shape[:2]

        frac = config["longer_side_len"] / max(config["output_h"], config["output_w"])
        config["output_h"], config["output_w"] = int(config["output_h"] * frac), int(config["output_w"] * frac)
        config["original_h"], config["original_w"] = config["output_h"], config["output_w"]

        if image.ndim == 2:
            image = image[..., None].repeat(3, -1)
        config["gray_image"] = bool(np.sum(np.abs(image[..., 0] - image[..., 1])) == 0 and np.sum(np.abs(image[..., 1] - image[..., 2])) == 0)
        image = cv2.resize(image, (config["output_w"], config["output_h"]), interpolation=cv2.INTER_AREA)
        depth = read_MiDaS_depth(sample["depth_fi"], 3.0, config["output_h"], config["output_w"])

        if not (config["load_ply"] is True and os.path.exists(mesh_fi)):
            print(f"smoothing depth at {time.time()}", flush=True)
            _, vis_depths = sparse_bilateral_filtering(depth.copy(), image.copy(), config, num_iter=config["sparse_iter"], spdb=False)
            depth = vis_depths[-1]
            torch.cuda.empty_cache()

            print(f"loading inpainting models at {time.time()}", flush=True)
            depth_edge_model = Inpaint_Edge_Net(init_weights=True)
            depth_edge_model.load_state_dict(torch.load(config["depth_edge_model_ckpt"], map_location=device))
            depth_edge_model.to(device)
            depth_edge_model.eval()

            depth_feat_model = Inpaint_Depth_Net()
            depth_feat_model.load_state_dict(torch.load(config["depth_feat_model_ckpt"], map_location=device), strict=True)
            depth_feat_model.to(device)
            depth_feat_model.eval()

            rgb_model = Inpaint_Color_Net()
            rgb_model.load_state_dict(torch.load(config["rgb_feat_model_ckpt"], map_location=device))
            rgb_model.to(device)
            rgb_model.eval()

            print(f"writing inpainted mesh at {time.time()}", flush=True)
            result = write_ply(
                image,
                depth,
                sample["int_mtx"],
                mesh_fi,
                config,
                rgb_model,
                depth_edge_model,
                depth_edge_model,
                depth_feat_model,
            )
            if result is False:
                raise RuntimeError("3D Photo Inpainting mesh generation failed.")
            torch.cuda.empty_cache()

        # Validate the PLY before returning.
        read_ply(mesh_fi)
        print(f"mesh ready: {mesh_fi}", flush=True)


if __name__ == "__main__":
    main()
