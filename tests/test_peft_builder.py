from agentguard.model.peft_builder import estimate_vram_savings


def test_vram_savings_4bit_is_quarter():
    assert estimate_vram_savings(16.0, "nf4") == 4.0


def test_vram_savings_bf16_is_identity():
    assert estimate_vram_savings(16.0, "bf16") == 16.0


def test_vram_savings_int8_is_half():
    assert estimate_vram_savings(16.0, "int8") == 8.0
