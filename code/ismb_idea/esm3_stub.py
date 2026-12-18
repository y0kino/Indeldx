"""动态拦截所有 biotite.* 导入（序列打分不需要它）。"""
import sys, types
class _Any:
    def __init__(self,*a,**k): pass
    def __call__(self,*a,**k): return _Any()
    def __getattr__(self,n): return _Any()
    def __iter__(self): return iter([])
    def __mro_entries__(self,bases): return (object,)
class _Mod(types.ModuleType):
    def __getattr__(self,n):
        if n.startswith('__'): raise AttributeError(n)
        m=_Any(); setattr(self,n,m); return m
class _Finder:
    def find_module(self, fullname, path=None):
        return self if fullname=='biotite' or fullname.startswith('biotite.') else None
    def find_spec(self, fullname, path=None, target=None):
        if fullname=='biotite' or fullname.startswith('biotite.'):
            import importlib.machinery
            return importlib.machinery.ModuleSpec(fullname, self)
        return None
    def create_module(self, spec):
        m=_Mod(spec.name); m.__path__=[]; return m
    def exec_module(self, module): pass
sys.meta_path.insert(0, _Finder())
