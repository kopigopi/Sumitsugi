from src.clean import Index, normalize, quality, signature


def test_preserve():
    assert normalize("\ufeffか\u3099Ａ!！ｶﾞ\r\n\r\nあ\x00\u200b") == "がＡ!！ｶﾞ\n\nあ"


def test_filter():
    assert quality("こんにちは"*10)
    for bad in ["あ"*49, "あ"*15+"一"*85, "あ"*80+"\ue014", "123"*30, "https://かな"*40]:
        assert not quality(bad)


def test_cross_split_index():
    index = Index()
    source = "".join(chr(0x3041+i%80) for i in range(500))
    assert not index.duplicate(source, signature(source))
    for text in [source, source+"追記"]:
        assert index.duplicate(text, signature(text))
    assert not index.duplicate("別"*100, signature("別"*100))
    index.file.close()
