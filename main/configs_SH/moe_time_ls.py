"""
MOE / mymodel2 共用的时间样本列表生成工具。

独立成模块，避免从 moe_train_config 导入时触发其模块级副作用
(如 create_logger 创建 work_dir)。
"""

import pandas as pd


def gene_moe_time_ls(time_ls, freq, step_ls, met_prb_dict, apl_prb_dict, threshold=1.0):
    """
    生成 MOE 模型的时间样本列表。

    与 gene_fc01_interStep_time_ls 的区别:
        - 不需要 fc0-1 (t-1 时刻)
        - 不需要 inter_steps (逐小时插值)
        - 校验历史窗口 + 预测窗口的连续性

    Args:
        time_ls:        时间点列表 (pd.DatetimeIndex)
        freq:           时间步间隔 (小时), 默认 6
        step_ls:        T 值列表, 如 [12]
        met_prb_dict:   气象数据缺失时间点字典
        apl_prb_dict:   污染物数据缺失时间点字典
        threshold:      允许的 apl 缺失比例, 1.0 = 不允许缺失

    Returns:
        time_step_dict: {T: [[fc0_str, T], ...]}
    """
    prb_dict = {}
    prb_dict.update(met_prb_dict)
    prb_dict.update(apl_prb_dict)

    time_step_dict = {}

    for itime in time_ls:
        fc0_str = itime.strftime('%Y%m%d%H')

        if fc0_str in prb_dict:
            continue

        for T in step_ls:
            hist_ok = True
            for i in range(T):
                offset = -(T - 1 - i)
                hist_time = itime + pd.Timedelta(f'{int(offset * freq)}H')
                hist_str = hist_time.strftime('%Y%m%d%H')
                if hist_str in apl_prb_dict:
                    hist_ok = False
                    break
            if not hist_ok:
                continue

            fc_ok = True
            for i in range(1, T + 1):
                fc_time = itime + pd.Timedelta(f'{int(i * freq)}H')
                fc_str = fc_time.strftime('%Y%m%d%H')
                if fc_str in apl_prb_dict:
                    fc_ok = False
                    break
            if not fc_ok:
                continue

            fc0_1_str = (itime - pd.Timedelta(f'{freq}H')).strftime('%Y%m%d%H')
            if fc0_str in met_prb_dict or fc0_1_str in met_prb_dict:
                continue

            sample = [fc0_str, T]
            if T in time_step_dict:
                time_step_dict[T].append(sample)
            else:
                time_step_dict[T] = [sample]

    return time_step_dict


def gene_my2_moe_time_ls(time_ls, freq, step_ls, met_prb_dict, apl_prb_dict, threshold=1.0):
    """
    为 mymodel2 模型生成与 MOE 对齐的时间样本列表。

    校验逻辑: 与 gene_moe_time_ls 完全一致 (校验 T 步历史 + T 步预测窗口)
    输出格式: mymodel2 兼容 ([fc0_1_str, fc0_str, fc_str, istep])
    """
    prb_dict = {}
    prb_dict.update(met_prb_dict)
    prb_dict.update(apl_prb_dict)

    time_step_dict = {}

    for itime in time_ls:
        fc0_str = itime.strftime('%Y%m%d%H')

        if fc0_str in prb_dict:
            continue

        for T in step_ls:
            hist_ok = True
            for i in range(T):
                offset = -(T - 1 - i)
                hist_time = itime + pd.Timedelta(f'{int(offset * freq)}H')
                hist_str = hist_time.strftime('%Y%m%d%H')
                if hist_str in apl_prb_dict:
                    hist_ok = False
                    break
            if not hist_ok:
                continue

            fc_ok = True
            for i in range(1, T + 1):
                fc_time = itime + pd.Timedelta(f'{int(i * freq)}H')
                fc_str = fc_time.strftime('%Y%m%d%H')
                if fc_str in apl_prb_dict:
                    fc_ok = False
                    break
            if not fc_ok:
                continue

            fc0_1_str = (itime - pd.Timedelta(f'{freq}H')).strftime('%Y%m%d%H')
            if fc0_str in met_prb_dict or fc0_1_str in met_prb_dict:
                continue

            fc_str = (itime + pd.Timedelta(f'{int(T * freq)}H')).strftime('%Y%m%d%H')
            sample = [fc0_1_str, fc0_str, fc_str, T]
            if T in time_step_dict:
                time_step_dict[T].append(sample)
            else:
                time_step_dict[T] = [sample]

    return time_step_dict
