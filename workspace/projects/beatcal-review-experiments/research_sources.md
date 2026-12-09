# 独立测量参考

本次实际查阅NeuroKit2官方文档与0.2.12发布页：

- https://neuropsychology.github.io/NeuroKit/functions/ecg.html
- https://neuropsychology.github.io/NeuroKit/_modules/neurokit2/ecg/ecg_delineate.html
- https://pypi.org/project/neurokit2/0.2.12/

采用`ecg_clean(method="neurokit")`和`ecg_delineate(method="dwt", check=False)`。按文档返回的`ECG_R_Onsets`、`ECG_R_Offsets`计算自动QRS时宽，按`ECG_T_Offsets`计算自动QT。这里使用自动检测R峰，不宣称有数据库专家描记真值。

上述文档将DWT与Martínez等的波形描记研究联系起来，也提醒形态差异会影响描记表现。本包不把软件方法用于本数据就等同于在AF数据库上完成了描记准确性验证。

所有生成和参考信号均使用相同单位、清理与描记规则；不以网络生成核的宽度代替完整QRS时长。没有为了获得有利结果而对不同模型使用不同描记器或正常范围剔除规则。
