# Language Guided Multitask ACT for FRANKA --- hydra version

### Installation

- You should create a several symbol link to the essential dependencies, including

    ```bash
    ln -s <YOUR_DATASET> ./data_tmp
    ln -s <YOUR_R2S2R_ENV> ./franka_sim
    ln -s <YOUR_R2S2R_ASSETS_ENV> ./assets
    ```

- Install the package
    ```
    pip install open3d==0.16.0
    pip install einops
    pip install hydra-core
    pip install ftfy
    ```
- Install the MinkovskiEngine.

### Hydra-based configuration
The configs are all contained in [configs](configs). Hydra utilizes totally config for the model configuration making the hyper-parameter more readable.
Moreover, it makes parsing hyper-parameters more flexible, e.g.
```yaml
camera_names: ${tasks.camera_names}  # from the tasks
skip_mirrored_data: false
dataset_dir: ${tasks.dataset_dir}  # from the tasks
stats_dir_l: null
batch_size_train: ${batch_size}  # from the main
batch_size_val: ${batch_size}  # from the main
```
The `camera_names` and `batch_size` can just be parsed to the dataset by HYDRA.
### Formal Environment and Policy Definition
- The `temporal agg` processing is merged in the `BasePolicy` of [policy.py](agents/policy.py), to reuse `temporal agg` in different environments.
- Every policy use `BasePolicy` of [policy.py](agents/policy.py) as common parent class to reuse the logic of data preprocessing and action postprocessing.
    ```python
    @torch.inference_mode
    def _postprocess(self, raw_action):
        raw_action = raw_action.squeeze(0).cpu().numpy()
        post_process = lambda a: a * self._stats['action_std'] + self._stats['action_mean']
        return post_process(raw_action)

    @torch.inference_mode
    def _preprocess(self,datas):
        pre_process = lambda s_qpos: (s_qpos - self._stats['qpos_mean']) / self._stats['qpos_std']
        datas["qpos"] = torch.from_numpy(pre_process(datas["qpos"])).float().cuda().unsqueeze(0)
        datas["image"] = get_image(datas["image"],self.cfgs.camera_names)
    ```
- `BasicEnv` in [base.py](environments/base.py) enables Environments to have shared `eval_agent` and `run_agent` processing function, which is used for simulation parallel testing and real world inferencing perspectively. 


### Task Definition

- Define task's parameters in [tasks](configs/tasks) folder, just create a file for new task. 
```
dataset_dir: ./data_tmp/press_button0519
episode_len: 250
mask_preprocessing: one_object
camera_names: 
 - cam_high_seg
targets:
 - chemistry test tube
 - rack
```
- You should also make sure the [dataset](dataset/episode_dataset.py) loading the data in the way you want. The data preprocessing has been definition through registered [mask_preprocessing](dataset/mask_preprocessing.py) and used by

    ```python
    decompressed_image = PREPROCESSING_FUNCTION_REGISTRY["one_object"](decompressed_image,gripper=False)
    ```


### Usage

for train use: (default, batch_size=16)
```
python imitate_episodes_multitask.py tasks=franka_beaker ckpt_dir=./logs/multask_beaker_gpn_qpos batch_size=16
```
for dual arm train: 
```
python imitate_episodes_multitask.py tasks=franka_beaker ckpt_dir=./logs/dual_mul_test batch_size=16
```
for sim eval:
```
python eval_episodes_run_multask.py environments=franka_sim ckpt_dir=logs/multask_beaker_gpn_qpos debug=true
```


for real eval:
```
python eval_episodes_run.py environments.mode=right environments.init_qpos=right_cabinet ckpt_dir=logs/open_cabinet_0606 debug=true temporal_agg=true
```

### TODO
- [x] Franka SimEnv Support & testing
    - [ ] evaluation on the server
- [x] Real FrankaEnv testing
- [x] Sparse Conv & Dataset Support
- [x] CLIP  & Dataset Support
- [ ] Flexible Module Replacing for DETRVAE (Currently including some hardcode)
- [ ] initial state encoding

### TODO for ablation

- [ ] BBOX  & Dataset Support
- [ ] 3D & Dataset Support





