# State representations the planner can work in.
#   r0: true state + real physics
#   r1: true state + learned world model
#   r2: frozen V-JEPA 2 features + learned world model
#   r3: CNN trained from scratch + learned world model (pendulum only)
# Each checkpoint saves which task it was trained on in meta["env"].

from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from proj.data import load_features, load_transitions
from proj.device import DEVICE
from proj.envs import UPRIGHT_STATE, state_features
from proj.models import load_checkpoint, restore, world_model_from
from proj.probes import fit_state_probe, targets_to_state
from proj.tasks import get_task


def raw_dataset_z(repr_name, features="mean", task=None):
    # unnormalized inputs for every dataset state, shape (episodes, steps + 1, dim)
    task = task or get_task()
    if repr_name == "r1":
        states = torch.from_numpy(load_transitions(task.data_dir)["states"])
        return task.state_features(states).float().numpy()
    if repr_name == "r2":
        f = load_features(keys=(features,), root=task.features_dir)[features]
        return np.array(f.reshape(*f.shape[:2], -1), dtype=np.float32)
    raise ValueError(f"no fixed inputs for {repr_name}")


class Representation:
    default_ckpt = ""
    device = DEVICE

    def __init__(self, ckpt):
        self.ckpt = Path(ckpt)
        self._ckpt = load_checkpoint(self.ckpt, self.device)
        self.meta = self._ckpt["meta"]
        self.task = get_task(self.meta.get("env", "pendulum"))  # old checkpoints are pendulum
        self.wm = world_model_from(self._ckpt, self.device)
        self.goal_spaces = {}  # name -> fn(z) giving the features we measure goal distance in

    @property
    def distance_ckpt(self):
        return self.ckpt.with_name(f"{self.ckpt.stem}_dist.pt")

    def reset(self, env):
        pass

    def step(self, z, a):
        return self.wm.step(z, a)

    def value(self, z):
        return self.wm.value(z)

    def goal_z(self):
        return self.embed_states(np.array([self.task.goal_state]))[0]

    def goal_features(self, z, space):
        if space not in self.goal_spaces:
            raise ValueError(f"{type(self).__name__} has no goal space {space!r}")
        return self.goal_spaces[space](z)

    def goal(self, space):
        return self.goal_features(self.goal_z(), space)


class R1LearnedState(Representation):
    default_ckpt = "r1.pt"

    def __init__(self, ckpt):
        super().__init__(ckpt)
        self.goal_spaces = {
            name: lambda z, f=f: f(self.state(z)) for name, f in self.task.goal_spaces().items()
        }

    def state(self, z):
        return self.task.features_to_state(self.wm.denormalize(z))

    def observe(self, env):
        return self.embed_states(self.task.get_state(env)[None])[0]

    def embed_states(self, states):
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        return self.wm.normalize(self.task.state_features(states))

    def dataset_z(self):
        z = raw_dataset_z("r1", task=self.task)
        return self.wm.normalize(torch.from_numpy(z).to(self.device))


class R0TrueDynamics(R1LearnedState):
    # same as r1 but uses the real physics (still loads r1.pt for the value / distance heads)
    device = "cpu"  # tensors are tiny, cpu is faster

    def step(self, z, a):
        state, reward = self.task.torch_step(self.state(z), a)
        return self.embed_states(state), reward


class ClipRepresentation(Representation):
    # sees 2-frame clips (previous frame, current frame) so velocity is visible

    def __init__(self, ckpt):
        super().__init__(ckpt)
        self._prev = None

    def encode(self, clips):
        raise NotImplementedError

    def reset(self, env):
        self._prev = self.task.clip_at(env, *self.task.get_state(env))[0]

    def observe(self, env):
        frame = self.task.render_obs(env)
        z = self.encode(np.stack([self._prev, frame])[None])[0]
        self._prev = frame
        return z

    def embed_states(self, states, batch=32):
        clips = self.task.clips_at(states)
        return torch.cat([self.encode(clips[i : i + batch]) for i in range(0, len(clips), batch)])


class R2LearnedVJEPA(ClipRepresentation):
    default_ckpt = "r2.pt"
    WHITEN_DIMS = 64

    def __init__(self, ckpt):
        super().__init__(ckpt)
        self.features = self.meta["features"]
        self.goal_spaces = {
            "vjepa": self.wm.denormalize,
            "vjepa_white": lambda z: z @ self._whitener[0] + self._whitener[1],
        }
        # probe_* spaces use state labels, they're just for analysis (pendulum only)
        if self.task.name == "pendulum":
            self.goal_spaces |= {
                "probe_angle": lambda z: state_features(self.state(z), "angle"),
                "probe_trig": lambda z: state_features(self.state(z), "trig"),
            }

    @cached_property
    def encoder(self):
        from proj.vjepa import VJEPAEncoder  # slow to load, only import when needed

        return VJEPAEncoder(self.device)

    def encode(self, clips):
        return self.wm.normalize(self.encoder.encode(clips)[self.features].flatten(1))

    def dataset_z(self):
        return self.wm.normalize(self._raw_dataset)

    @cached_property
    def _raw_dataset(self):
        z = raw_dataset_z("r2", self.features, self.task)
        return torch.from_numpy(z).to(self.device)

    @cached_property
    def _probe(self):
        states = load_transitions(self.task.data_dir)["states"]
        return fit_state_probe(self._raw_dataset.cpu().numpy(), states, self.device)

    def state(self, z):
        return targets_to_state(self._probe(self.wm.denormalize(z)))

    @cached_property
    def _whitener(self):
        # normalization + whitening folded into z @ w + b
        mean, proj = pca_whitener(self._raw_dataset.flatten(0, 1), self.WHITEN_DIMS)
        return self.wm.z_std[:, None] * proj, (self.wm.z_mean - mean) @ proj

    def goal(self, space):
        if space.startswith("probe_"):
            # use the exact upright state, the probe is a bit off
            upright = torch.tensor(UPRIGHT_STATE, device=self.device)
            return state_features(upright, space.removeprefix("probe_"))
        return self.goal_features(self.goal_z(), space)


class R3ScratchCNN(ClipRepresentation):
    default_ckpt = "r3.pt"

    def __init__(self, ckpt):
        from proj.cnn import PixelEncoder

        super().__init__(ckpt)
        self.encoder = restore(PixelEncoder(**self.meta["cnn"]), self._ckpt["encoder"], self.device)
        self.goal_spaces = {"latent": lambda z: z}

    @torch.no_grad()
    def encode(self, clips):
        from proj.cnn import downsample

        return self.encoder(downsample(clips).to(self.device))

    def dataset_z(self):
        from proj.cnn import encode_pixels, load_pixels

        return encode_pixels(self.encoder, load_pixels(), self.device)


def pca_whitener(x, dims):
    mean = x.mean(0)
    xc = x - mean
    cov = (xc.T @ xc / (len(x) - 1)).cpu().double()  # mps doesn't support float64
    eigval, eigvec = torch.linalg.eigh(cov)
    eigval, eigvec = eigval.flip(0)[:dims], eigvec.flip(1)[:, :dims]  # largest first
    return mean, (eigvec / eigval.sqrt()).float().to(x.device)


REPRESENTATIONS = {
    "r0": R0TrueDynamics,
    "r1": R1LearnedState,
    "r2": R2LearnedVJEPA,
    "r3": R3ScratchCNN,
}


def make_representation(name, ckpt=None, env="pendulum"):
    # default checkpoint is <task.models_dir>/<name>.pt (r0 uses r1.pt)
    cls = REPRESENTATIONS[name]
    rep = cls(ckpt or get_task(env).models_dir / cls.default_ckpt)
    if rep.task.name != env:
        raise ValueError(f"{rep.ckpt} was trained on {rep.task.name}, not {env} (pass --env)")
    return rep
