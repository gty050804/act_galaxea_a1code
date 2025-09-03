import os
from tqdm import trange
import multiprocessing as mp
import torch
import wandb
import numpy as np
from .utils import set_seed_full, Rate
from .viser_wrapper import ViserWrapper
from .flask_wrapper import FlaskWrapper
import time
def assign_process_to_cpu(pid, cpus):
    os.sched_setaffinity(pid, cpus)

import logging
log = logging.getLogger(__name__)

class BasicEnv:
    def __init__(self,num_rolls,
                 max_step_per_roll,
                 debug,
                 n_cores, 
                 seed,*args, **kwargs
                 ):
        
        self.num_episode = num_rolls
        self.max_step_per_episode = max_step_per_roll
        self._debug = debug
        self.n_cores = n_cores
        self.seed = seed


    def _env_init(self, *args,**kwargs):
        return None, None

    def _get_obs(self):
        raise NotImplementedError("This method should be overridden by subclasses.")
    
    def _env_reset(self, context, seed , *args, **kwargs):
        raise NotImplementedError("This method should be overridden by subclasses.")

    def _debug_vis(self,obs):
        raise NotImplementedError("This method should be overridden by subclasses.")

    def eval_agent(self, agent, contexts, success, pid, cpu_set):

        if not self._debug:
            assign_process_to_cpu(os.getpid(), cpu_set)

        set_seed_full(pid)

        env, infos = self._env_init(seed=self.seed + contexts[0])
        
        for i in contexts:

            env, infos, obs = self._env_reset(context=i, seed=self.seed + i, env=env,infos=infos)

            agent.reset()


            text = "#{}, ".format(i)
            for j in trange(self.max_step_per_episode,desc=text, position=i):
                
                obs = self._get_obs(env,obs,infos)

                obs["t"] = j

                if self._debug:
                    self._debug_vis(obs)

                action = agent.predict(obs)

                
                obs, r, done, _ = env.step(action)

                if r == 1:
                    success[i] = r
                    break

        env.close()
    
    def test_agent(self, agent, cpu_set=None, epoch=None):
        # logging.info("Start testing agent")

        if cpu_set is None:
            num_cpu = min(self.n_cores, mp.cpu_count())
            cpu_set = [i for i in range(num_cpu)]
        else:
            num_cpu = len(cpu_set)

        # logging.info("there is {} cpus".format(num_cpu))


        success = torch.zeros([self.num_episode]).share_memory_()

        all_runs = self.num_episode

        contexts = np.arange(self.num_episode)

        repeat_num = all_runs // num_cpu 
        repeat_res = all_runs % num_cpu

        workload_array = np.ones([num_cpu], dtype=int)
        workload_array[:repeat_res] += repeat_num
        workload_array[repeat_res:] = repeat_num

        assert np.sum(workload_array) == all_runs

        ind_workload = np.cumsum(workload_array)
        ind_workload = np.concatenate([[0], ind_workload])

        if self._debug:
            
            for i in range(self.n_cores):
                kwargs={
                                    "agent": agent,
                                    "contexts": contexts[ind_workload[i]:ind_workload[i + 1]],
                                    "success": success,
                                    "pid": i,
                                    "cpu_set": set(cpu_set[i:i + 1])
                                }
                self.eval_agent(**kwargs)
        else:

            ctx = mp.get_context('spawn')
            processes_list = []

            for i in range(self.n_cores):
                p = ctx.Process(target=self.eval_agent,
                                kwargs={
                                    "agent": agent,
                                    "contexts": contexts[ind_workload[i]:ind_workload[i + 1]],
                                    "success": success,
                                    "pid": i,
                                    "cpu_set": set(cpu_set[i:i + 1])
                                },
                                )
                p.start()
                processes_list.append(p)

            [p.join() for p in processes_list]

        success_rate = torch.mean(success, dim=-1)
        average_success = torch.mean(success_rate).item()

        log.info(f'success array {success.detach()}')

        # custom_step = f"{epoch}_custom_step"
        # wandb.define_metric(custom_step)
        # wandb.define_metric(f"{epoch}_tasks_success", step_metric=custom_step)

        # wandb.log({f"epoch{epoch}_average_success": average_success})
        log.info(f"Average success rate {average_success}")
    def run_agent(self, agent):

        set_seed_full(1000)
        env, infos = self._env_init(seed=0)

        from .h5_utils import InferH5File

        rate = Rate(15)

        writer = InferH5File(["qpos"],
                             ["cam_high_rgb","cam_high_depth","cam_high_seg","cam_high_rgb_ori"],"logs/record")

        ViserWrapper.namedWindow()

        if hasattr(agent, "set_image_processor"):
            if self.clip_generator is None:
                raise ValueError("clip_generator is not set, please set it before running the agent.")
            agent.set_image_processor(self.clip_generator)
        while True:
            writer.reset()

            ViserWrapper.reset()

            self.reset_lang()
            
            env, infos, obs = self._env_reset(context=None, seed=None, env=env,infos=infos)

            agent.reset()
            
            for j in trange(self.max_step_per_episode):
                
                obs = self._get_obs(env,obs,infos)

                obs["t"] = j

                if self._debug:
                    self._debug_vis(obs)

                action = agent.predict(obs)

                writer.update_obs(action, obs)

                obs, done = env.step(action)

                
                if done:
                    break
                
                flag_end, flag_lang = ViserWrapper.waitKey(0.01)
                if flag_lang:
                    ViserWrapper.reset_lang = False
                    self.reset_lang()
                if flag_end:
                    break


                rate.sleep()
            if input("save?(y or n)") == 'y':
                writer.save()
            if input("continue?(y or n)") == 'n':
                break

        env.close()
    

    def _set_clip_features(self,clip_features):
        """
        Get the language goal from the text.
        """
        if len(clip_features) > 1:
            self.left_latent_goal = clip_features[0]
            self.right_latent_goal = clip_features[1]
        else:
            self.latent_goal = clip_features[0]
    
    def set_clip_generator(self, clip_generator):
        """
        Set the clip generator to get the language goal from the text.
        """
        self.clip_generator = clip_generator
        
    def reset_lang(self):
        
        # lang_text = input("new language text:")
        # words = lang_text.strip().split()
        
        # get skill
        left_skill, left_targets, right_skill, right_targets = ViserWrapper.get_skill_and_targets()
        self.left_targets = left_targets
        self.right_targets = right_targets
        log.info("set left skill: {}, right skill: {}".format(left_skill, right_skill))
        log.info("left targets: \n {} \n right targets: \n {}".format(left_targets, right_targets))
        clip_features = self.clip_generator.get_text_token([left_skill.strip(),right_skill.strip()]).cpu()
        self._set_clip_features(clip_features)


    
