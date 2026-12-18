"""py3.11 兼容补丁。"""
import typing, typing_extensions

if not hasattr(typing, 'TypeAliasType'):
    class TypeAliasType:
        def __init__(self, name, value, *, type_params=()):
            self.__name__=name; self.__value__=value; self.__type_params__=type_params
        def __repr__(self): return self.__name__
        def __getitem__(self, item): return self
    typing.TypeAliasType = TypeAliasType

# ParamSpec: 吞掉 infer_variance 关键字
try:
    typing_extensions.ParamSpec('_T', infer_variance=True)
except TypeError:
    _orig_ps = typing.ParamSpec
    def _ps(name, *a, **k):
        k.pop('infer_variance', None)
        k.pop('default', None)
        return _orig_ps(name, *a, **k)
    typing.ParamSpec = _ps
    typing_extensions.ParamSpec = _ps
