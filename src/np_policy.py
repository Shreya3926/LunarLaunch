"""Load an SB3 PPO MlpPolicy without torch (numpy-only forward pass)."""
import io, pickle, zipfile
import numpy as np

class _Storage:
    def __init__(self, arr): self.arr = arr

def _rebuild(storage, offset, size, stride, *a, **k):
    n = int(np.prod(size)) if len(size) else 1
    flat = storage.arr[offset: offset + n] if not stride or len(size) == 0 else None
    return np.array(storage.arr).reshape(size) if offset == 0 else flat.reshape(size)

class _U(pickle.Unpickler):
    def __init__(self, f, z, prefix):
        super().__init__(f); self.z = z; self.prefix = prefix
    def find_class(self, mod, name):
        if name == '_rebuild_tensor_v2': return _rebuild
        if name == 'OrderedDict':
            import collections; return collections.OrderedDict
        if mod == 'torch' and name.endswith('Storage'):
            return np.dtype('float32')
        return super().find_class(mod, name)
    def persistent_load(self, pid):
        _, dtype, key, _, numel = pid
        raw = self.z.read(f'{self.prefix}/data/{key}')
        return _Storage(np.frombuffer(raw, dtype=np.float32, count=numel))

def load_state(model_zip):
    outer = zipfile.ZipFile(model_zip)
    z = zipfile.ZipFile(io.BytesIO(outer.read('policy.pth')))
    prefix = z.namelist()[0].split('/')[0]
    return _U(io.BytesIO(z.read(f'{prefix}/data.pkl')), z, prefix).load()

class NumpyPPO:
    def __init__(self, model_zip):
        sd = load_state(model_zip)
        g = lambda k: np.array(sd[k], dtype=np.float32)
        self.W = [(g(f'mlp_extractor.policy_net.{i}.weight'), g(f'mlp_extractor.policy_net.{i}.bias')) for i in (0, 2)]
        self.Wa, self.ba = g('action_net.weight'), g('action_net.bias')
    def logits(self, obs):
        h = np.asarray(obs, dtype=np.float32)
        for W, b in self.W: h = np.tanh(W @ h + b)
        return self.Wa @ h + self.ba
    def act(self, obs, deterministic=True, rng=None):
        l = self.logits(obs)
        if deterministic: return int(np.argmax(l))
        p = np.exp(l - l.max()); p /= p.sum()
        return int((rng or np.random).choice(len(p), p=p))