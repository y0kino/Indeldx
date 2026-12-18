"""在 py3.11 下修补 typing_extensions 与内建 ParamSpec 的冲突。"""
import typing, typing_extensions, sys
# 若 typing_extensions 的 ParamSpec 调用内建但传 infer_variance, 替换为兼容包装
try:
    typing_extensions.ParamSpec('X', infer_variance=True)
except TypeError:
    _orig = typing.ParamSpec
    class _PS(_orig):
        def __init__(self, name, *a, infer_variance=False, **k):
            super().__init__(name, *a, **k)
    typing.ParamSpec = _PS
    typing_extensions.ParamSpec = _PS
