import importlib




def import_from(module_name, name):
    """
    动态地从指定模块导入一个具体的对象。
    
    参数:
    - module_name: 字符串，指定模块的名称。
    - name: 字符串，需要从模块中导入的对象名称。

    返回:
    - 导入的对象。
    """
    module = importlib.import_module(module_name)
    return getattr(module, name)


def build_model(cfg):
    model_type = cfg.model_type
    model_name = cfg.model_name
    module_name = f'main.model.{model_type}.{model_name}'
    
    build_model = import_from(module_name, 'build_model')
    model = build_model(cfg)
    return model




    
    
    
    
    
    