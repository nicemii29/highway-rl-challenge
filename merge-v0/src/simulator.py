"""merge-v0 environment wrapper and Numba training simulator.

* ``MergeObservation`` / ``make_env``: the original highway-env ``merge-v0`` with the permitted
  observation change only (35-dimensional vector). Used for evaluation.
* Numba simulator (``sim_step`` and friends): a re-implementation of merge-v0's bicycle model,
  IDM/MOBIL traffic, collision check and reward, used **for training data generation only**.
  ``verify_simulator()`` checks it against the original environment with identical seeds and actions.

Extracted from merge-v0.ipynb (Step 0.1 and Step 4.1) without changing its behaviour.
"""

import math
import warnings

import gymnasium as gym
import highway_env  # noqa: F401  (registers the highway-env environments)
import numpy as np
from numba import njit, prange

warnings.filterwarnings(
    "ignore",
    message=r".*environment .* is out of date.*",
    category=DeprecationWarning,
)

ENV_ID = "merge-v0"
OBS_DIM = 35
ACTION_DIM = 5

OBS_CONFIG = {
    "type": "Kinematics",
    "features": ["x", "y", "vx", "vy", "heading"],
    "vehicles_count": 5,
    "absolute": True,
    "normalize": False,
    "see_behind": True,           # also observe vehicles behind
    "include_obstacles": False,
    "order": "fixed",             # fixed row per vehicle, no distance sorting
}


# ---------------------------------------------------------------------------
# Original environment (evaluation)
# ---------------------------------------------------------------------------

class MergeObservation(gym.Wrapper):
    """Kinematics (5, 5) + previous action + step + estimated timers of other vehicles -> (35,)"""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (35,), np.float32)

    def _build(self, frame):
        out = np.zeros(35, dtype=np.float32)
        out[:25] = frame.reshape(-1)
        if self.last_action is not None:
            out[25 + self.last_action] = 1.0
        out[30] = self.t
        out[31:35] = self.timer
        return out

    def reset(self, **kwargs):
        frame, info = self.env.reset(**kwargs)
        self.t, self.last_action = 0, None
        self.timer = ((frame[1:5, 0].astype(np.float64) + frame[1:5, 1]) * np.pi) % 1.0
        return self._build(frame), info

    def step(self, action):
        frame, reward, terminated, truncated, info = self.env.step(action)
        self.t += 1
        self.last_action = int(action)
        for _ in range(15):                                   # 1 step = 15 frames
            self.timer = np.where(self.timer > 1.0, 0.0, self.timer) + 1 / 15
        return self._build(frame), reward, terminated, truncated, info


def make_env(env_id: str = ENV_ID, render_mode=None):
    env = gym.make(env_id, render_mode=render_mode, config={"observation": dict(OBS_CONFIG)})
    return MergeObservation(env)


def check_env_config():
    """Assert that every environment setting except the observation is left at its default."""
    default_env, env = gym.make(ENV_ID), make_env()
    default_config = {k: v for k, v in default_env.unwrapped.config.items() if k != "observation"}
    current_config = {k: v for k, v in env.unwrapped.config.items() if k != "observation"}
    assert default_config == current_config, "Environment settings other than the observation were changed."
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,) and int(env.action_space.n) == ACTION_DIM
    default_env.close(); env.close()


# ---------------------------------------------------------------------------
# Numba simulator (training only)
# ---------------------------------------------------------------------------

# Per-vehicle state (14): x y heading speed lane target_lane target_speed timer crashed impact_x impact_y has_impact steering accel
N_STATE=14
PI=math.pi
# lanes: 0,1 ab;2,3,4 bc;5,6 cd;7 jk;8 kb
LX=np.array([0,0,230,230,230,310,310,0,150.])
LY=np.array([0,4,0,4,8,0,4,14.5,11.25])
LL=np.array([230,230,80,80,80,150,150,150,80.])
ROAD=np.array([0,0,1,1,1,2,2,3,4])
FORB=np.array([0,0,0,0,1,0,0,1,1])
NEXT=np.array([2,3,5,6,6,5,6,8,4])
AMP=3.25; PUL=2*PI/160.; PHA=PI/2
OBSX,OBSY=310.,8.
@njit
def wrap(x): return ((x+PI)%(2*PI))-PI
@njit
def loc(l,x,y):
    s=x-LX[l]; r=y-LY[l]
    if l==8: r-=AMP*math.sin(PUL*s+PHA)
    return s,r
@njit
def hat(l,s):
    if l==8: return math.atan(AMP*PUL*math.cos(PUL*s+PHA))
    return 0.0
@njit
def closest(x,y,h):
    b=0;bd=1e18
    for l in range(9):
        s,r=loc(l,x,y)
        d=abs(r)+max(s-LL[l],0.)+max(-s,0.)+abs(wrap(h-hat(l,s)))
        if d<bd: bd=d;b=l
    return b
@njit
def nz(x):
    if abs(x)>1e-2: return x
    return 1e-2 if x>=0 else -1e-2
@njit
def neigh(S,i,l):
    s,_=loc(l,S[i,0],S[i,1])
    f=-1;r=-1;sf=0.;sr=0.
    for j in range(6):
        if j==i: continue
        if j==5: sv,lat=loc(l,OBSX,OBSY)
        else: sv,lat=loc(l,S[j,0],S[j,1])
        if not(abs(lat)<=3. and -5.<=sv<LL[l]+5.): continue
        if s<=sv and (f<0 or sv<=sf): sf=sv;f=j
        if sv<s and (r<0 or sv>sr): sr=sv;r=j
    return f,r
@njit
def gap(S,i,j):
    c=math.cos(S[i,2]);sn=math.sin(S[i,2]);v=S[i,3]
    if j==5: vx=0.;vy=0.
    else: vx=S[j,3]*math.cos(S[j,2]);vy=S[j,3]*math.sin(S[j,2])
    dv=(v*c-vx)*c+(v*sn-vy)*sn
    return 10.+v*1.5+v*dv/(2*math.sqrt(15.))
@njit
def ldist(S,i,j):
    l=int(S[i,4])
    a=loc(l,OBSX,OBSY)[0] if j==5 else loc(l,S[j,0],S[j,1])[0]
    return a-loc(l,S[i,0],S[i,1])[0]
@njit
def idm(S,i,f):
    if i<0 or i==5: return 0.
    ts=min(max(S[i,6],0.),20.)
    a=3.*(1-(max(S[i,3],0.)/abs(nz(ts)))**4.)
    if f>=0: a-=3.*(gap(S,i,f)/nz(ldist(S,i,f)))**2.
    return a
@njit
def steer(S,i):
    l=int(S[i,5]);s,r=loc(l,S[i,0],S[i,1]);v=S[i,3]
    fh=hat(l,s+v*0.1)
    hc=math.asin(min(max(-(1/0.6)*r/nz(v),-1.),1.))
    hr=fh+min(max(hc,-PI/4),PI/4)
    rate=(1/0.2)*wrap(hr-S[i,2])
    sl=math.asin(min(max(2.5/nz(v)*rate,-1.),1.))
    return min(max(math.atan(2*math.tan(sl)),-PI/3),PI/3)
@njit
def reach(l,x,y):
    if FORB[l]: return False
    s,r=loc(l,x,y)
    return abs(r)<=8. and 0<=s<LL[l]+5.
@njit
def follow(S,i):
    l=int(S[i,5]); s,_=loc(l,S[i,0],S[i,1])
    if s>LL[l]-2.5: S[i,5]=NEXT[l]
@njit
def ego_ctl(S):
    S[0,12]=steer(S,0); S[0,13]=(1/0.6)*(S[0,6]-S[0,3])
@njit
def ego_act(S,a):
    if a==3 or a==4:
        k=min(max(round((S[0,3]-20)/10*2),0),2)+(1 if a==3 else -1)
        k=min(max(k,0),2); S[0,6]=20.+5*k
        follow(S,0)
    else:
        follow(S,0)
        if a==0 or a==2:
            l=int(S[0,5]);m=l+(1 if a==2 else -1)
            if m<0 or m>8 or ROAD[m]!=ROAD[l]: m=l
            if reach(m,S[0,0],S[0,1]): S[0,5]=m
    ego_ctl(S)
@njit
def mobil(S,i,l):
    np_,nf=neigh(S,i,l)
    if idm(S,nf,i)<-2.: return False
    op,of=neigh(S,i,int(S[i,4]))
    return not (idm(S,i,np_)-idm(S,i,op)<0.2)
@njit
def npc_act(S,i):
    if S[i,8]>0: return
    follow(S,i)
    if S[i,4]!=S[i,5]:
        l=int(S[i,4]);t=int(S[i,5])
        if ROAD[l]==ROAD[t]:
            for j in range(5):
                if j!=i and S[j,4]!=t and S[j,5]==t:
                    d=ldist(S,i,j)
                    if 0<d<gap(S,i,j): S[i,5]=S[i,4];break
    elif S[i,7]>1.0:
        S[i,7]=0.
        l=int(S[i,4])
        for m in (l-1,l+1):
            if m<0 or m>8 or ROAD[m]!=ROAD[l]: continue
            if not reach(m,S[i,0],S[i,1]): continue
            if abs(S[i,3])<1: continue
            if mobil(S,i,m): S[i,5]=m
    S[i,12]=steer(S,i)
    f,_=neigh(S,i,int(S[i,4])); a=idm(S,i,f)
    if S[i,4]!=S[i,5]:
        f,_=neigh(S,i,int(S[i,5])); a=min(a,idm(S,i,f))
    S[i,13]=min(max(a,-6.),6.)
@njit
def poly(x,y,h,L,W):
    P=np.empty((5,2));c=math.cos(h);s=math.sin(h)
    for k in range(5):
        kk=k%4
        px=-L/2 if kk<2 else L/2
        py=-W/2 if (kk==0 or kk==3) else W/2
        P[k,0]=c*px-s*py+x;P[k,1]=s*px+c*py+y
    return P
@njit
def proj(P,nx,ny):
    a=1e18;b=-1e18
    for k in range(5):
        p=P[k,0]*nx+P[k,1]*ny
        a=min(a,p);b=max(b,p)
    return a,b
@njit
def idist(a,b,c,d): return c-b if a<c else a-d
@njit
def collide(S,i,j,dt):
    if j==5: ox=OBSX;oy=OBSY;oh=0.;ov=0.;od=math.sqrt(8.);L=2.;W=2.
    else: ox=S[j,0];oy=S[j,1];oh=S[j,2];ov=S[j,3];od=math.sqrt(29.);L=5.;W=2.
    if math.hypot(ox-S[i,0],oy-S[i,1])>(math.sqrt(29.)+od)/2+S[i,3]*dt: return
    A=poly(S[i,0],S[i,1],S[i,2],5.,2.);B=poly(ox,oy,oh,L,W)
    dx=(S[i,3]*math.cos(S[i,2])-ov*math.cos(oh))*dt
    dy=(S[i,3]*math.sin(S[i,2])-ov*math.sin(oh))*dt
    it=True;wi=True;md=1e18;tx=0.;ty=0.
    for q in range(2):
        P=A if q==0 else B
        for k in range(4):
            nx=-P[k+1,1]+P[k,1];ny=P[k+1,0]-P[k,0];n=math.hypot(nx,ny);nx/=n;ny/=n
            a0,a1=proj(A,nx,ny);b0,b1=proj(B,nx,ny)
            if idist(a0,a1,b0,b1)>0: it=False
            vp=nx*dx+ny*dy
            if vp<0: a0+=vp
            else: a1+=vp
            d=idist(a0,a1,b0,b1)
            if d>0: wi=False
            if not it and not wi: break
            if abs(d)<md:
                md=abs(d)
                if (S[i,0]-ox)*nx+(S[i,1]-oy)*ny>0: tx=nx;ty=ny
                else: tx=-nx;ty=-ny
    if wi:
        if j==5: S[i,9]=md*tx;S[i,10]=md*ty;S[i,11]=1
        else:
            S[i,9]=md*tx/2;S[i,10]=md*ty/2;S[i,11]=1
            S[j,9]=-md*tx/2;S[j,10]=-md*ty/2;S[j,11]=1
    if it:
        S[i,8]=1
        if j<5: S[j,8]=1
@njit
def sim_step(S,a):
    """Advance state S in place by one policy step (= 15 frames) and return (reward, done)."""
    dt=1/15.
    for fr in range(15):
        if fr==0: ego_act(S,a)
        follow(S,0);ego_ctl(S)
        for i in range(1,5): npc_act(S,i)
        for i in range(5):
            if i>0: S[i,7]+=dt
            if S[i,8]>0: S[i,12]=0.;S[i,13]=-S[i,3]
            if S[i,3]>40: S[i,13]=min(S[i,13],40-S[i,3])
            be=math.atan(0.5*math.tan(S[i,12]))
            v=S[i,3]
            S[i,0]+=v*math.cos(S[i,2]+be)*dt;S[i,1]+=v*math.sin(S[i,2]+be)*dt
            if S[i,11]>0:
                S[i,0]+=S[i,9];S[i,1]+=S[i,10];S[i,8]=1;S[i,11]=0
            S[i,2]+=v*math.sin(be)/2.5*dt
            S[i,3]+=S[i,13]*dt
            S[i,4]=closest(S[i,0],S[i,1],S[i,2])
        for i in range(5):
            for j in range(i+1,6): collide(S,i,j,dt)
    l=int(S[0,4]); lid=l-(0 if l<2 else 2 if l<5 else 5 if l<7 else l)
    r=-1.*S[0,8]+0.1*lid+0.2*(S[0,3]-20)/10
    if a==0 or a==2: r-=0.05
    for i in range(0,5):
        if S[i,4]==4: r-=0.5*(S[i,6]-S[i,3])/S[i,6]
    return (r+1.5)/1.8, bool(S[0,8]>0 or S[0,0]>370)


@njit
def reset_state(S):
    """Same initial distribution as MergeEnv._make_vehicles."""
    S[:] = 0
    S[0, 0] = 30; S[0, 1] = 4; S[0, 3] = 30; S[0, 4] = 1; S[0, 5] = 1; S[0, 6] = 30
    P = (90., 70., 5.); V = (29., 31., 31.5)
    for i in range(3):
        l = np.random.randint(0, 2); x = P[i] + np.random.uniform(-5., 5.); v = V[i] + np.random.uniform(-1., 1.)
        S[i+1, 0] = x; S[i+1, 1] = 4*l; S[i+1, 3] = v; S[i+1, 4] = l; S[i+1, 5] = l; S[i+1, 6] = v
        S[i+1, 7] = ((x + 4*l) * PI) % 1.0
    S[4, 0] = 110; S[4, 1] = 14.5; S[4, 3] = 20; S[4, 4] = 7; S[4, 5] = 7; S[4, 6] = 30
    S[4, 7] = (124.5 * PI) % 1.0


def seeded_state(seed):
    """Same initial state as env.reset(seed=seed)."""
    g, _ = gym.utils.seeding.np_random(int(seed))
    S = np.zeros((5, N_STATE))
    S[0, :7] = 30, 4, 0, 30, 1, 1, 30
    for i, (p, v) in enumerate([(90., 29.), (70., 31.), (5., 31.5)]):
        l = int(g.integers(2)); x = p + g.uniform(-5., 5.); v = v + g.uniform(-1., 1.)
        S[i+1, :8] = x, 4*l, 0, v, l, l, v, ((x + 4*l) * np.pi) % 1.0
    S[4, :8] = 110, 14.5, 0, 20, 7, 7, 30, (124.5 * np.pi) % 1.0
    return S


@njit
def observe(S, phase, t, last_action, o):
    """Same 35-dimensional observation as MergeObservation."""
    for i in range(5):
        k = 5 * i
        o[k] = S[i, 0]; o[k+1] = S[i, 1]
        o[k+2] = S[i, 3] * math.cos(S[i, 2]); o[k+3] = S[i, 3] * math.sin(S[i, 2]); o[k+4] = S[i, 2]
    for a in range(5):
        o[25+a] = 1. if a == last_action else 0.
    o[30] = t
    for i in range(4):
        timer = phase[i]                         # value estimated from the first-frame position
        for _ in range(15 * t):
            if timer > 1.0:
                timer = 0.0
            timer += 1 / 15
        o[31+i] = timer


@njit
def timer_from_position(S):
    """Estimate initial timers from the first-frame observed positions (x, y) only, using the same
    formula as MergeObservation.reset. The simulator's internal timers (S[:, 7]) are never read
    when building observations."""
    out = np.empty(4)
    for i in range(4):
        out[i] = ((S[i+1, 0] + S[i+1, 1]) * PI) % 1.0
    return out


@njit(parallel=True)
def reset_batch(S, phase, t, last_action, mask):
    for i in prange(len(S)):
        if mask[i]:
            reset_state(S[i]); phase[i] = timer_from_position(S[i]); t[i] = 0; last_action[i] = -1


@njit(parallel=True)
def observe_batch(S, phase, t, last_action, O):
    for i in prange(len(S)):
        observe(S[i], phase[i], t[i], last_action[i], O[i])


@njit(parallel=True)
def expand_batch(S, phase, t, next_S, next_O, R, D):
    """Run all five actions from every state."""
    for i in prange(len(S)):
        for a in range(5):
            next_S[i, a] = S[i]
            r, d = sim_step(next_S[i, a], a)
            R[i, a] = r; D[i, a] = d
            observe(next_S[i, a], phase[i], t[i] + 1, a, next_O[i, a])


@njit(parallel=True)
def step_batch(S, A, R, D):
    for i in prange(len(S)):
        R[i], D[i] = sim_step(S[i], A[i])


@njit
def seed_numba(seed):
    np.random.seed(seed)


def verify_simulator(n_episodes=60):
    """Simulator parity check: observations, rewards and terminations must match the original
    environment for identical seeds and actions."""
    env, rng = make_env(), np.random.default_rng(0)
    max_obs = max_reward = steps = crashes = 0
    for seed in range(n_episodes):
        obs, _ = env.reset(seed=seed)
        S, t, a, done, o = seeded_state(seed), 0, -1, False, np.zeros(35, np.float32)
        phase, random_rate = timer_from_position(S), rng.random()
        while not done:
            observe(S, phase, t, a, o)
            max_obs = max(max_obs, float(np.abs(o - obs).max()))
            a = int(rng.integers(5)) if rng.random() < random_rate else 4
            obs, reward, done, _, info = env.step(a)
            sim_reward, sim_done = sim_step(S, a)
            max_reward = max(max_reward, abs(reward - sim_reward))
            assert done == sim_done, (seed, t)
            t += 1; steps += 1
        crashes += info["crashed"]
    env.close()
    print(f"{n_episodes} episodes / {steps} steps ({crashes} collision episodes included)")
    print(f"max error  observation: {max_obs:.1e}  reward: {max_reward:.1e}")
    assert max_obs < 1e-3 and max_reward < 1e-6, "Does not match the original environment. Check the highway-env version."
    print("Simulator matches the original merge-v0.")
    return {"episodes": n_episodes, "steps": steps, "crashes": int(crashes),
            "max_obs_error": max_obs, "max_reward_error": max_reward}


if __name__ == "__main__":
    check_env_config()
    verify_simulator()
