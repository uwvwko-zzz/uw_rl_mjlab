import torch
import pytest
from src.tasks.velocity.config.dog27.locomotion.mdp.performance_curriculum import outcome,reset_performance,state_for


def test_tracking_uses_quality_not_final_distance():
    valid=torch.tensor([10.,10.,10.,3.,10.,10.]);fraction=torch.tensor([.9,.6,.4,.9,.9,.9])
    failed=torch.tensor([False,False,False,False,True,False]);no=torch.zeros(6,dtype=torch.bool)
    up,down=outcome(valid,fraction,torch.tensor([1.,1.,1.,1.,1.,.5]),failed,no,valid*0,valid*0,no,valid*0)
    assert up.tolist()==[True,False,False,False,False,False]
    assert down.tolist()==[False,False,True,False,True,True]


def test_stairs_and_walls_have_process_gates():
    valid=torch.ones(6)*10;zero=valid*0;no=torch.zeros(6,dtype=torch.bool)
    stairs=torch.tensor([1,1,1,0,0,0],dtype=torch.bool);wall=~stairs
    up,down=outcome(valid,valid*0+1,valid*0+1,no,stairs,torch.tensor([3.,2.,0.,0.,0.,0.]),torch.tensor([3.,7.,0.,1.,1.,0.]),wall,torch.tensor([0,0,0,2,1,0]))
    assert up.tolist()==[True,False,False,True,False,False]
    assert down.tolist()==[False,True,False,False,True,False]


def test_reset_does_not_clear_streaks_or_other_envs():
    from types import SimpleNamespace as S
    env=S(num_envs=2,device='cpu');s=state_for(env)
    s['wins'][:]=1;s['steps'][:]=3;s['valid'][:]=5
    reset_performance(env,torch.tensor([0]))
    assert s['wins'].tolist()==[1.,1.]
    assert s['steps'].tolist()==[0.,3.]
    assert torch.isnan(s['reference'][0])


def test_only_rough_uses_performance_course():
    from src.tasks.velocity.config.dog27.locomotion.env_cfgs import dog27_rough_blind_env_cfg,dog27_flat_blind_env_cfg
    from src.tasks.velocity.config.dog27.locomotion.mdp.performance_curriculum import performance_curriculum
    c=dog27_rough_blind_env_cfg()
    assert c.curriculum['terrain_levels'].func is performance_curriculum
    assert 'course_performance' in c.metrics
    assert 'course_performance' not in dog27_flat_blind_env_cfg().metrics


@pytest.mark.parametrize('gravity',[[0.,0.,-1.],[.5592,0.,-.8290]])
def test_stairs_count_stable_new_heights_and_cannot_repeat_one_step(gravity):
    from types import SimpleNamespace as S
    from src.tasks.velocity.config.dog27.locomotion.mdp.performance_curriculum import collect_performance
    class Scene(dict): pass
    pos=torch.zeros(1,4,3);pos[:,:,2]=.097
    robot=S(data=S(body_link_pos_w=pos,projected_gravity_b=torch.tensor([gravity]),
                  root_link_lin_vel_b=torch.zeros(1,3),root_link_ang_vel_b=torch.zeros(1,3)),
            find_bodies=lambda *a,**kw:(list(range(4)),None))
    scene=Scene(robot=robot,wheel_ground_contact=S(data=S(found=torch.ones(1,4),force=torch.zeros(1,4,3))))
    scene.env_origins=torch.zeros(1,3)
    scene.terrain=S(cfg=S(terrain_generator=S(sub_terrains={'pyramid_stairs':S(step_height_range=(.025,.294230769)), 'high_wall':None},num_rows=10,difficulty_range=(0.,.65))),terrain_types=torch.zeros(1,dtype=torch.long),terrain_levels=torch.zeros(1,dtype=torch.long))
    env=S(num_envs=1,device='cpu',scene=scene,command_manager=S(get_command=lambda _:torch.zeros(1,3)),common_step_counter=0,step_dt=.02)
    collect_performance(env)
    for h in [.025,0.,.025,0.,.025]:
        for _ in range(8):
            pos[:,:,2]=.097+h;env.common_step_counter+=1;collect_performance(env)
    assert env._performance_course['steps'][0]==1
    for h in [.05,.075]:
        for _ in range(8):
            pos[:,:,2]=.097+h;env.common_step_counter+=1;collect_performance(env)
    assert env._performance_course['steps'][0]==3


def test_two_successes_promote_three_failures_demote_and_top_stays_top():
    from types import SimpleNamespace as S
    from src.tasks.velocity.config.dog27.locomotion.mdp.performance_curriculum import performance_curriculum
    terrain=S(cfg=S(terrain_generator=S(sub_terrains={'flat':None},num_rows=3)),terrain_types=torch.zeros(2,dtype=torch.long),terrain_levels=torch.tensor([0,2]))
    def update(ids,up,down):terrain.terrain_levels[ids]=(terrain.terrain_levels[ids]+up.long()-down.long()).clamp(0,2)
    terrain.update_env_origins=update
    env=S(num_envs=2,device='cpu',scene=S(terrain=terrain),extras={'log':{}},termination_manager=S(terminated=torch.tensor([False,True])))
    s=state_for(env);s['valid'][:]=10;s['good'][:]=9;s['elapsed'][:]=10;s['upright'][:]=10
    ids=torch.arange(2)
    performance_curriculum(env,ids);assert terrain.terrain_levels.tolist()==[0,2]
    performance_curriculum(env,ids);assert terrain.terrain_levels.tolist()==[1,2]
    performance_curriculum(env,ids);assert terrain.terrain_levels.tolist()==[1,1]
    terrain.terrain_levels[0]=2
    for _ in range(4):performance_curriculum(env,ids)
    assert terrain.terrain_levels[0]==2
    assert 'Course/flat/tracking_error_fraction_total' in env.extras['log']


def test_downstairs_counts_downward_levels_without_requiring_ascent():
    from types import SimpleNamespace as S
    from src.tasks.velocity.config.dog27.locomotion.mdp.performance_curriculum import record_stair_steps
    env=S(num_envs=1,device='cpu');s=state_for(env)
    stable=torch.tensor([True]);height=torch.tensor([.1])
    for h in [0.,-.1,-.2,-.3]:
        for _ in range(8):record_stair_steps(s,torch.full((1,4),h),height,stable,.02)
    assert s['down_steps'][0]==3
    assert s['steps'][0]==0
    for h in [-.2,-.3,-.2,-.3]:
        for _ in range(8):record_stair_steps(s,torch.full((1,4),h),height,stable,.02)
    assert s['down_steps'][0]==3


def test_airborne_spawn_then_landing_does_not_count_downstairs():
    from types import SimpleNamespace as S
    from src.tasks.velocity.config.dog27.locomotion.mdp.performance_curriculum import record_stair_steps
    env=S(num_envs=1,device='cpu');s=state_for(env);height=torch.tensor([.025])
    for _ in range(8):record_stair_steps(s,torch.full((1,4),.2),height,torch.tensor([False]),.02)
    for _ in range(8):record_stair_steps(s,torch.zeros(1,4),height,torch.tensor([True]),.02)
    assert s['down_steps'][0]==0 and s['steps'][0]==0


def test_rough_uses_mean_error_instead_of_all_axes_instantaneous_pass_fraction():
    valid=torch.ones(3)*10;no=torch.zeros(3,dtype=torch.bool)
    success,failure=outcome(valid,torch.tensor([.3,.9,.9]),torch.ones(3),no,no,valid*0,valid*0,no,valid*0,
        rough=~no,mean_error=torch.tensor([[.1,.1,.2],[.45,.1,.1],[.25,.17,.3]]))
    assert success.tolist()==[True,False,False]
    assert failure.tolist()==[False,True,False]


def test_downhill_qualified_steps_drive_course_success():
    from types import SimpleNamespace as S
    from src.tasks.velocity.config.dog27.locomotion.mdp.performance_curriculum import performance_curriculum
    terrain=S(cfg=S(terrain_generator=S(sub_terrains={'pyramid_stairs':None},num_rows=3)),terrain_types=torch.zeros(1,dtype=torch.long),terrain_levels=torch.zeros(1,dtype=torch.long))
    def update(ids,up,down):terrain.terrain_levels[ids]=(terrain.terrain_levels[ids]+up.long()-down.long()).clamp(0,2)
    terrain.update_env_origins=update
    env=S(num_envs=1,device='cpu',scene=S(terrain=terrain),extras={'log':{}},termination_manager=S(terminated=torch.tensor([False])))
    s=state_for(env);s['down_steps'][:]=3;s['elapsed'][:]=20;s['upright'][:]=20
    for _ in range(2):performance_curriculum(env,torch.tensor([0]))
    assert terrain.terrain_levels[0]==1
    assert env.extras['log']['Course/pyramid_stairs/success_fraction_total']==1


def test_split_support_during_movement_never_accumulates_stall():
    from types import SimpleNamespace as S
    from src.tasks.velocity.config.dog27.locomotion.mdp.performance_curriculum import update_stall
    s=state_for(S(num_envs=2,device='cpu'))
    for _ in range(350):update_stall(s,torch.tensor([True,True]),torch.tensor([True,False]),.02)
    assert s['stall_peak'][0]==0
    assert s['stall_peak'][1]>6
    update_stall(s,torch.tensor([True,True]),torch.tensor([True,True]),.02)
    assert s['stall'].sum()==0
