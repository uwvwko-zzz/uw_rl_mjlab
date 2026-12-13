"""Independent wall course with a small flat-ground command rehearsal split."""
from dataclasses import dataclass
import numpy as np
import mujoco
import torch
from mjlab.terrains.terrain_generator import SubTerrainCfg,TerrainGeometry,TerrainOutput
from mjlab.managers.scene_entity_config import SceneEntityCfg
from ...locomotion.mdp import stair_lane
from ...locomotion.mdp.terrain_diagnostics import log_terrain_progress


@dataclass(kw_only=True)
class WallFlatCfg(SubTerrainCfg):
    def function(self,difficulty,spec,rng):
        floor=spec.body('terrain').add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,pos=[4.,4.,-.05],size=[4.,4.,.05])
        return TerrainOutput(origin=np.array([1.,4.,0.]),geometries=[TerrainGeometry(geom=floor)])


def task_state(env):
    if not hasattr(env,'_high_wall_task'):
        env._high_wall_task={k:torch.zeros(env.num_envs,device=env.device) for k in ('attempt','elapsed','wins','losses')}
        env._high_wall_task['last_step']=-1
        env._high_wall_task['outcomes']=torch.zeros(3,device=env.device)
    return env._high_wall_task


def collect(env):
    progress=stair_lane.update_wall_progress(env);state=task_state(env)
    if state['last_step']!=env.common_step_counter:
        state['last_step']=env.common_step_counter
        robot=env.scene['robot'];ids,_=robot.find_bodies(('FR_foot','FL_foot','RR_foot','RL_foot'),preserve_order=True)
        pos=robot.data.body_link_pos_w[:,ids]-env.scene.env_origins[:,None,:]
        xs=torch.tensor(stair_lane.WALL_X,device=env.device)
        near=(((pos[:,:,0,None]-xs).abs()<.25)&(pos[:,:,1,None].abs()<.5)).any(-1).any(-1)
        moving=env.command_manager.get_command('twist')[:,:2].norm(dim=1)>.1
        state['attempt']+=near*moving*stair_lane.wall_mask(env)*env.step_dt
        state['elapsed']+=env.step_dt
    return progress['done'].sum(1).float()


def reset(env,env_ids,pose_range,velocity_range,asset_cfg=SceneEntityCfg('robot')):
    stair_lane.reset_lane_root(env,env_ids,pose_range,velocity_range,asset_cfg)
    if hasattr(env,'_high_wall_task'):
        for key in ('attempt','elapsed'):env._high_wall_task[key][env_ids]=0


def classify(done,failed,attempt,elapsed):
    success=(done>=2)&~failed
    failure=~success&(failed|((attempt>=.5)&(elapsed>=5.)))
    return success,failure


def curriculum(env,env_ids):
    collect(env);state=task_state(env);terrain=env.scene.terrain
    before=terrain.terrain_levels[env_ids].clone();wall=stair_lane.wall_mask(env)[env_ids]
    done=env._wall_progress['done'][env_ids].sum(1)
    success,failure=classify(done,env.termination_manager.terminated[env_ids],state['attempt'][env_ids],state['elapsed'][env_ids])
    success &= wall;failure &= wall
    state['wins'][env_ids]=torch.where(success,state['wins'][env_ids]+1,torch.where(failure,0.,state['wins'][env_ids]))
    state['losses'][env_ids]=torch.where(failure,state['losses'][env_ids]+1,torch.where(success,0.,state['losses'][env_ids]))
    up=wall&(state['wins'][env_ids]>=2);down=wall&(state['losses'][env_ids]>=3)
    top=terrain.cfg.terrain_generator.num_rows-1
    terrain.update_env_origins(env_ids,up&(before<top),down&(before>0))
    state['wins'][env_ids]=torch.where(up,0.,state['wins'][env_ids]);state['losses'][env_ids]=torch.where(down,0.,state['losses'][env_ids])
    state['outcomes']+=torch.stack((success.sum(),failure.sum(),(wall&~(success|failure)).sum())).float()
    for j,key in enumerate(('success','failure','unassessed')):
        env.extras['log'][f'Course/high_wall/{key}_fraction_total']=state['outcomes'][j]/state['outcomes'].sum().clamp_min(1)
    log_terrain_progress(env,env_ids,before)
    walls=stair_lane.wall_mask(env)
    heights=stair_lane.wall_height(env)
    env.extras['log']['Curriculum/wall_height_m']=(heights*walls).sum()/walls.sum().clamp_min(1)
    return (terrain.terrain_levels.float()*walls).sum()/walls.sum().clamp_min(1)


def boundary(env):
    pos=env.scene['robot'].data.root_link_pos_w-env.scene.env_origins
    return (pos[:,0]<-.7)|(pos[:,0]>6.5)|(pos[:,1].abs()>3.5)
