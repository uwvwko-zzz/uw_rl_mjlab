"""TPin3 reward adapter and distance-conditioned jump shaping."""
REWARD_REVISION = "standing_distance_balanced_v4_yaw"
import torch
from .commands import term


def reward(env,kind):return term(env).kernel_reward(kind)


def unsafe(env):
    term(env)
    d=env.scene['robot'].data
    height=d.root_link_pos_w[:,2]-env.scene.env_origins[:,2]
    return (d.projected_gravity_b[:,:2].norm(dim=-1)>.70)|(height<.30)


def privileged_jump(env):
    t=term(env);s=t.machine;data=env.scene['robot'].data
    return torch.cat(((data.root_link_pos_w[:,2]-env.scene.env_origins[:,2])[:,None],
                      (s.stage[:,None]==torch.arange(4,device=env.device)).float(),
                      s.target_height[:,None],s.target_distance[:,None]),dim=-1)


def takeoff_delay(env, grace_seconds=.3):
    """One penalty per step, regardless of how many wheels remain grounded.

    Only during the height pulse, after time to crouch/push. A qualified upward
    all-wheel flight latches this off for the command, including later bounces.
    """
    s=term(env).machine
    active=s.input_height>=s.settings.trigger_height
    late=s.age>grace_seconds+1e-6
    grounded=s.contact_filt.any(dim=-1)
    return (active & late & grounded & ~s.qualified_takeoff & ~s.has_jumped).float()


def flight_leg_height_spread(env, tolerance=.04, scale=.10):
    """Penalize excessive wheel-centre height spread in the chassis frame.

    A common tuck/extension is free. Body pitch/roll is handled by the original
    attitude rewards rather than confused with unequal leg configurations.
    """
    from mjlab.utils.lab_api.math import quat_apply_inverse
    t=term(env);s=t.machine;robot=env.scene['robot'];d=robot.data
    if not hasattr(t,'_flight_wheel_body_ids'):
        t._flight_wheel_body_ids=robot.find_bodies(
            ('FR_foot','FL_foot','RR_foot','RL_foot'),preserve_order=True)[0]
    relative=d.body_link_pos_w[:,t._flight_wheel_body_ids]-d.root_link_pos_w[:,None,:]
    quaternion=d.root_link_quat_w[:,None,:].expand(-1,4,-1)
    heights=quat_apply_inverse(quaternion,relative)[...,2]
    spread=heights.amax(dim=-1)-heights.amin(dim=-1)
    excess=(spread-tolerance).clamp_min(0.)/scale
    flight=s.mid_air & s.settled_after_init & (s.target_height>=s.settings.trigger_height)
    return excess.square()*flight.float()


def _huber(error):
    error=error.abs()
    quadratic=error.clamp(max=1.)
    return .5*quadratic.square()+(error-quadratic)


def _jump_forward_velocity_score(env, t, min_scale=.20, relative_scale=.50):
    """Continuous forward progress, independent of lateral push-off motion.

    For nonzero targets: zero speed earns zero, target speed earns one, and
    moving backwards or overshooting costs reward. Huber tails do not flatten
    exponentially while the policy is still learning to generate impulse.
    """
    s=t.machine;d=env.scene['robot'].data
    vx=(d.root_link_lin_vel_w[:,:2]*s.heading).sum(-1)
    reference=s.jump_velocity[:,0]
    scale=(reference.abs()*relative_scale).clamp_min(min_scale)
    baseline=_huber(reference/scale)
    error=_huber((vx-reference)/scale)
    forward=(baseline-error)/baseline.clamp_min(.1)
    return torch.where(reference.abs()>.01,forward,1.-error)


def jump_launch_velocity(env):
    """Track forward impulse throughout grounded launch, including t<0.1s.

    Vertical launch already has its own shaping term. It must not multiply
    this reward away during crouching. Vertical-only requests need no forward
    impulse and receive no extra stationary launch reward here.
    """
    from src.assets.robots.dog27.jump import REQUEST
    t=term(env);s=t.machine
    active=(s.stage==REQUEST)&~s.mid_air&(s.input_height>=s.settings.trigger_height)&(s.target_distance>.01)
    return _jump_forward_velocity_score(env,t)*active


def jump_flight_velocity(env):
    t=term(env)
    return _jump_forward_velocity_score(env,t)*t.machine.first_flight


def jump_lateral_velocity(env, scale=.30):
    """Separate lateral cost: never multiplies away forward learning signals."""
    from src.assets.robots.dog27.jump import REQUEST
    t=term(env);s=t.machine;d=env.scene['robot'].data
    vy=d.root_link_lin_vel_w[:,1]*s.heading[:,0]-d.root_link_lin_vel_w[:,0]*s.heading[:,1]
    launch=(s.stage==REQUEST)&(s.input_height>=s.settings.trigger_height)
    return _huber(vy/scale)*(launch|s.first_flight)


def _jump_yaw_window(s):
    from src.assets.robots.dog27.jump import REQUEST
    return ((s.stage==REQUEST)|s.first_flight|s.events['landing'])&(s.target_height>=s.settings.trigger_height)


def jump_heading_error(env, scale=.17453292519943295):
    """Hold the request heading through launch, flight and first touchdown.

    Signed atan2 wraps at +/-pi; an arbitrary initial world heading is free.
    The angle cost is additive and never erases forward-progress rewards.
    """
    t=term(env);s=t.machine;q=env.scene['robot'].data.root_link_quat_w
    hx=1.-2.*(q[:,2].square()+q[:,3].square())
    hy=2.*(q[:,0]*q[:,3]+q[:,1]*q[:,2])
    cross=hy*s.heading[:,0]-hx*s.heading[:,1]
    dot=hx*s.heading[:,0]+hy*s.heading[:,1]
    error=torch.atan2(cross,dot)
    return _huber(error/scale)*_jump_yaw_window(s)


def jump_yaw_rate(env, scale=.50):
    """Damp twisting during a jump; ordinary commanded turning stays free."""
    t=term(env);s=t.machine
    yaw_rate=env.scene['robot'].data.root_link_ang_vel_b[:,2]
    return _huber(yaw_rate/scale)*_jump_yaw_window(s)


def jump_predicted_landing(env):
    """Dense first-flight endpoint shaping; no credit for ground rolling."""
    t=term(env);s=t.machine;d=env.scene['robot'].data
    p=d.root_link_pos_w-env.scene.env_origins
    vz=d.root_link_lin_vel_w[:,2]
    remaining=(vz+torch.sqrt(vz.square()+2*9.81*(p[:,2]-s.settings.stand_height).clamp_min(0.)))/9.81
    endpoint=p[:,:2]+d.root_link_lin_vel_w[:,:2]*remaining[:,None]
    delta=endpoint-s.origin_xy
    along=(delta*s.heading).sum(-1)
    across=delta[:,1]*s.heading[:,0]-delta[:,0]*s.heading[:,1]
    return (1./(1.+((along-s.target_distance)/.10).square()+(across/.05).square()))*s.first_flight


def jump_first_landing_distance(env):
    s=term(env).machine
    score=1./(1.+((s.distance-s.target_distance)/s.settings.distance_tolerance).square()
                 +(s.lateral/s.settings.lateral_tolerance).square())
    return score*s.events['landing']


def jump_first_landing_distance_error(env, forward_scale=.10, lateral_scale=.05):
    """Fixed-metre Huber cost, independent of the requested distance.

    The distance snapshot is frozen at first touchdown, so later rolling can
    neither improve this cost nor cause it to be paid again. Failure before
    landing charges the missing distance once, so avoiding touchdown cannot
    evade this cost. No distance is credited for unlanded/ground travel.
    """
    s=term(env).machine
    missing=s.events['failure']&~s.has_jumped&(s.target_height>=s.settings.trigger_height)
    distance=torch.where(missing,torch.zeros_like(s.distance),s.distance)
    lateral=torch.where(missing,torch.zeros_like(s.lateral),s.lateral)
    forward=(distance-s.target_distance)/forward_scale
    return (_huber(forward)+_huber(lateral/lateral_scale))*(s.events['landing']|missing)


def jump_apex_height(env, scale=.05):
    """Score the latched apex on a 5 cm scale, during first flight/touchdown."""
    s=term(env).machine
    score=torch.exp(-((s.apex-s.target_height)/scale).square())
    active=(s.first_flight|s.events['landing'])&(s.target_height>=s.settings.trigger_height)
    return score*active


def jump_first_landing_height_error(env, scale=.05):
    """One-time Huber cost for undershooting or overshooting the actual apex."""
    s=term(env).machine
    error=(s.apex-s.target_height).abs()/scale
    quadratic=error.clamp(max=1.)
    return (.5*quadratic.square()+(error-quadratic))*s.events['landing']


def jump_liftoff_vertical_velocity(env, scale=.35):
    """Reward upward speed needed to reach the goal from measured liftoff height.

    Event-only: never constrains crouching, grounded preparation or later flight.
    The ballistic estimate is auxiliary; success still uses measured apex.
    """
    s=term(env).machine
    vz=env.scene['robot'].data.root_link_lin_vel_w[:,2]
    required=torch.sqrt(2*9.81*(s.target_height-s.position[:,2]).clamp_min(0.))
    score=torch.exp(-((vz-required)/scale).square())
    active=s.events['liftoff']&(vz>0)&(s.target_height>=s.settings.trigger_height)
    return score*active


def jump_success(env):return term(env).machine.events['success'].float()
def jump_failure(env):return term(env).machine.events['failure'].float()


def jump_ground_travel(env):
    """Discourage spending the requested jump distance before leaving ground."""
    from src.assets.robots.dog27.jump import REQUEST
    t=term(env);s=t.machine
    p=env.scene['robot'].data.root_link_pos_w[:,:2]-env.scene.env_origins[:,:2]
    drift=(p-s.origin_xy).norm(dim=-1)
    return ((drift-.03).clamp_min(0.)/.10).square()*(s.stage==REQUEST)


def jump_recovery_stop(env):
    from src.assets.robots.dog27.jump import RECOVERY
    t=term(env);s=t.machine;d=env.scene['robot'].data
    zero=(s.rolling.square().sum(-1)<=.05**2)
    mask=(s.stage==RECOVERY)&~s.mid_air&zero
    return (d.root_link_lin_vel_b[:,:2].square().sum(-1)+.2*d.root_link_ang_vel_b[:,2].square())*mask
