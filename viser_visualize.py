import argparse
import time
import h5py
import numpy as np
import json
import cv2
from tqdm import tqdm
import torch
import matplotlib.pyplot as plt
import io
from PIL import Image
import viser

parser = argparse.ArgumentParser()
parser.add_argument("--log_dir", type=str, default="data_tmp/grasp_brick")
parser.add_argument("--episode", type=int, default=0)
args = parser.parse_args()

file = f"{args.log_dir}/episode_{args.episode:05d}.hdf5"
camera_names = ["cam_high_rgb", "cam_high_seg", "cam_high_depth"]

with h5py.File(file, 'r') as root:
    try:
        is_sim = root.attrs['sim']
    except:
        is_sim = False

    compressed = True
    action = root["/actions"][()]
    qpos_all = root['/obs/qpos'][()]

    K = np.asarray(json.loads(root.attrs["K"])).reshape(3, 3)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    
    # breakpoint()

    # 绘制图表并上传
    fig, axes = plt.subplots(8, 2, figsize=(4, 6), dpi=100)
    for i in range(16):
        axes[i%8,i//8].scatter(np.arange(len(action)), action[:, i], c='r', label="action", s=3)
        axes[i%8,i//8].scatter(np.arange(len(qpos_all)), qpos_all[:, i], c='b', label="qpos", s=3)
        axes[i%8,i//8].set_title(f"Arm Joint {i}", fontsize=8)
        axes[i%8,i//8].tick_params(labelsize=6)
        axes[i%8,i//8].legend(fontsize=6)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    chart_img = np.array(Image.open(buf))
    plt.close()

    from environments.viser_wrapper import ViserWrapper
    ViserWrapper.namedWindow()
    ViserWrapper.reset()
    ViserWrapper.imshow("chart", chart_img)
    # server.add_image(
    #     name="chart",
    #     image=chart_img,
    #     render_width=32,
    #     render_height=36,
    #     position=np.asarray([35, 0, 0]),
    # )

    for start_ts in tqdm(range(len(action))):
        image_dict = {}
        for cam_name in camera_names:
            compressed_len = root[f"/compress_len/{cam_name}"]
            length = int(compressed_len[start_ts])
            image_bytes = root[f'/obs/{cam_name}'][start_ts][:length]
            if "rgb" in cam_name:
                image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
            else:
                image = cv2.imdecode(image_bytes, cv2.IMREAD_ANYDEPTH)
            image_dict[cam_name] = image

        rgb_image = image_dict["cam_high_rgb"]
        
        print([root.attrs["skill_names"][int(_)] for _ in root["/skill"][start_ts]])


        # server.add_image(
        #     name="rgb",
        #     image=rgb_image[:, :, ::-1],
        #     render_width=32*1.5,
        #     render_height=16*1.5,
        #     position=np.asarray([0, 0, 0]),
        # )

        ViserWrapper.imshow("rgb", rgb_image)
        flag1,flag2 = ViserWrapper.waitKey(0.05)
        if flag1:
            break
    ViserWrapper.closeAllWindows()
    print("Done visualizing with viser. Press Ctrl+C to exit.")


