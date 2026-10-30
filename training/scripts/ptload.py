import zipfile, pickle, numpy as np, collections
DT={'FloatStorage':np.float32,'LongStorage':np.int64,'HalfStorage':np.float16,'DoubleStorage':np.float64,'IntStorage':np.int32}
def load_pt(path):
    z=zipfile.ZipFile(path); root=z.namelist()[0].split('/')[0]
    class Stor:
        def __init__(s,name): s.name=name
    def rebuild(storage, offset, size, stride, *a):
        arr=storage
        n=int(np.prod(size)) if size else 1
        flat=arr[offset:offset+ (max((sz-1)*st for sz,st in zip(size,stride))+1 if size else 1)]
        return np.lib.stride_tricks.as_strided(arr[offset:], shape=size, strides=[s*arr.itemsize for s in stride]).copy()
    class U(pickle.Unpickler):
        def find_class(s, mod, name):
            if name=='_rebuild_tensor_v2': return rebuild
            if name=='OrderedDict': return collections.OrderedDict
            if mod.startswith('torch') and name.endswith('Storage'): return name
            return super().find_class(mod,name)
        def persistent_load(s, pid):
            _, typ, key, loc, numel = pid
            dt=DT[typ] if isinstance(typ,str) else np.float32
            return np.frombuffer(z.read(f'{root}/data/{key}'), dtype=dt)
    return U(z.open(f'{root}/data.pkl')).load()
