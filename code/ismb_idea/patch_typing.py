"""biotite 需要 typing.TypeAliasType (py3.12+)。在 py3.11 下补一个最小实现。"""
import typing
if not hasattr(typing,'TypeAliasType'):
    class TypeAliasType:
        def __init__(self, name, value, *, type_params=()):
            self.__name__=name; self.__value__=value
            self.__type_params__=type_params
        def __getitem__(self, params):
            raise TypeError('TypeAliasType is not subscriptable in this shim')
        def __or__(self, other): return typing.Union[self, other]
        def __repr__(self): return self.__name__
    typing.TypeAliasType=TypeAliasType
import sys
sys.modules.setdefault('_typing_shim', sys.modules[__name__])
