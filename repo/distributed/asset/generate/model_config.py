#!/usr/bin/env python3
"""
统一模型配置模块 - 支持 9 个固定型号代号

型号代号映射：
- 基准：S, M, L
- Extend（深度×2）：ES, EM, EL
- Width（宽度×2）：WS, WM, WL

每个代号映射为三个参数：
- base_size: S|M|L (决定基础超参)
- depth_mult: 1|2 (E* 为 2，其它为 1)
- width_mult: 1|2 (W* 为 2，其它为 1)
"""

from enum import Enum
from dataclasses import dataclass
from typing import Literal


class ModelCode(str, Enum):
    """9 个固定型号代号"""
    # 基准
    S = "S"
    M = "M"
    L = "L"
    # Extend (深度×2)
    ES = "ES"
    EM = "EM"
    EL = "EL"
    # Width (宽度×2)
    WS = "WS"
    WM = "WM"
    WL = "WL"


@dataclass
class ModelSpec:
    """模型规格"""
    code: ModelCode
    base_size: Literal["S", "M", "L"]
    depth_mult: int  # 1 or 2
    width_mult: int  # 1 or 2
    
    @property
    def is_extended(self) -> bool:
        """是否为深度扩展版本"""
        return self.depth_mult == 2
    
    @property
    def is_wide(self) -> bool:
        """是否为宽度扩展版本"""
        return self.width_mult == 2
    
    @property
    def display_name(self) -> str:
        """显示名称"""
        return self.code.value


def parse_model_code(code: str) -> ModelSpec:
    """
    将模型代号解析为 ModelSpec
    
    映射规则：
    - S/M/L: base=S/M/L, depth_mult=1, width_mult=1
    - ES/EM/EL: base=S/M/L, depth_mult=2, width_mult=1
    - WS/WM/WL: base=S/M/L, depth_mult=1, width_mult=2
    
    Args:
        code: 模型代号字符串 (S|M|L|ES|EM|EL|WS|WM|WL)
    
    Returns:
        ModelSpec 对象
    
    Raises:
        ValueError: 如果代号不在允许的 9 个值中
    """
    code = code.upper()
    
    # 验证代号
    try:
        model_code = ModelCode(code)
    except ValueError:
        valid_codes = ", ".join([c.value for c in ModelCode])
        raise ValueError(f"Invalid model code '{code}'. Must be one of: {valid_codes}")
    
    # 解析映射
    if code in ["S", "M", "L"]:
        # 基准版本
        return ModelSpec(
            code=model_code,
            base_size=code,
            depth_mult=1,
            width_mult=1
        )
    elif code in ["ES", "EM", "EL"]:
        # Extend 版本：深度×2
        base = code[1]  # 取第二个字符 (S/M/L)
        return ModelSpec(
            code=model_code,
            base_size=base,
            depth_mult=2,
            width_mult=1
        )
    elif code in ["WS", "WM", "WL"]:
        # Width 版本：宽度×2
        base = code[1]  # 取第二个字符 (S/M/L)
        return ModelSpec(
            code=model_code,
            base_size=base,
            depth_mult=1,
            width_mult=2
        )
    else:
        # 不应该到达这里（已经通过 Enum 验证）
        raise ValueError(f"Unexpected model code: {code}")


def get_all_model_codes() -> list[str]:
    """获取所有 9 个模型代号"""
    return [code.value for code in ModelCode]


def get_base_codes() -> list[str]:
    """获取基准代号 (S, M, L)"""
    return ["S", "M", "L"]


def get_extended_codes() -> list[str]:
    """获取深度扩展代号 (ES, EM, EL)"""
    return ["ES", "EM", "EL"]


def get_wide_codes() -> list[str]:
    """获取宽度扩展代号 (WS, WM, WL)"""
    return ["WS", "WM", "WL"]


# 示例和测试
if __name__ == "__main__":
    print("=" * 80)
    print("模型代号映射表")
    print("=" * 80)
    print(f"{'代号':<6} {'基准':<6} {'深度倍率':<10} {'宽度倍率':<10} {'说明':<20}")
    print("-" * 80)
    
    for code in get_all_model_codes():
        spec = parse_model_code(code)
        desc = ""
        if spec.depth_mult == 1 and spec.width_mult == 1:
            desc = "基准版本"
        elif spec.depth_mult == 2:
            desc = "深度扩展 (层数×2)"
        elif spec.width_mult == 2:
            desc = "宽度扩展 (通道×2)"
        
        print(f"{spec.code.value:<6} {spec.base_size:<6} {spec.depth_mult:<10} {spec.width_mult:<10} {desc:<20}")
    
    print("=" * 80)
    print("\n✓ 所有 9 个代号验证通过")

