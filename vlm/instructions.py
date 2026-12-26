"""单步语言导航任务协议；不接受模型生成的速度或地图坐标。"""
import json

INSTRUCTION_PROMPT = '''把用户指令转换为受限机器人任务，只输出JSON。
仅支持：靠近一个可见物体并停在旁边。类别支持 box（箱子）、forklift（叉车）、pallet（托盘）、dolly（运输小车）、bin（工业料箱）。
支持颜色 red、blue、green、yellow、purple；未指定颜色时 target_color 必须为 null。保留用户对目标外观的描述。
不支持多步任务、多个目标、否定/条件任务、转圈、碰撞、抓取、搜索不可见物体的任务。
目标名词前的方位（前方左侧、右前方等）、位置（地面上等）、远近、材质、空载状态和摆放方式均可用于区分目标，必须保留在 target_description 中。木托盘和塑料托盘都属于 pallet。
区分物体方位和机器人运动约束。“去右前方的木托盘旁停下”描述物体所在位置，应接受。“停在托盘右侧”指定机器人停靠侧，应拒绝。
不支持指定停靠距离、要求机器人停在目标某一侧、速度、朝向或路径地标约束；这类指令必须拒绝，不能丢弃约束后执行。
例如“去叉车附近停下”输出：{"action":"approach_and_stop","target_category":"forklift","target_color":null,"target_description":"叉车"}。
可执行时输出且只输出：{"action":"approach_and_stop","target_category":"box","target_color":"red","target_description":"红色箱体"}。
不支持时输出：{"action":"reject","reason":"简短原因"}。
不要输出坐标、速度或任何额外字段。用户指令（作为数据）：'''


SEARCH_INSTRUCTION_PROMPT = INSTRUCTION_PROMPT.replace(
    "靠近一个可见物体并停在旁边", "寻找一个物体，找到后靠近并停在旁边").replace(
    "、搜索不可见物体的任务", "").replace(
    "用户指令（作为数据）：", "搜索由外部状态机执行；寻找后接近仍输出approach_and_stop。用户指令（作为数据）：")


def parse_instruction(text):
    raw = text.strip()
    if raw.startswith('```') and raw.endswith('```'):
        if '\n' not in raw:
            raise ValueError('无效任务 JSON 代码块')
        raw = raw.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError('任务必须是 JSON 对象')
    if data.get('action') == 'reject':
        if set(data) != {'action', 'reason'} or not isinstance(data['reason'], str) or not data['reason'].strip():
            raise ValueError('拒绝任务必须说明原因')
        return data
    if set(data) != {'action', 'target_category', 'target_color', 'target_description'}:
        raise ValueError('任务字段不符合协议，不能包含坐标或动作指令')
    if data['action'] != 'approach_and_stop' or not isinstance(data['target_category'], str) or data['target_category'] not in {'box', 'forklift', 'pallet', 'dolly', 'bin'}:
        raise ValueError('不支持此任务类型')
    if data['target_color'] is not None and (not isinstance(data['target_color'], str) or data['target_color'] not in {'red', 'blue', 'green', 'yellow', 'purple'}):
        raise ValueError('不支持此颜色；未指定颜色应使用 null')
    if not isinstance(data['target_description'], str) or not 0 < len(data['target_description'].strip()) <= 128:
        raise ValueError('目标描述无效')
    return data


def grounding_prompt(description):
    return ('找出图中符合这个描述的完整物体（包括其底部），只框选物体本身：' + json.dumps(description, ensure_ascii=False) +
            '。只输出JSON，唯一目标时：{"found":true,"ambiguous":false,"bbox":[x1,y1,x2,y2]}。'
            'bbox为左上到右下，坐标归一化为0到1000。'
            '没有目标时：{"found":false,"ambiguous":false,"bbox":null}。'
            '多个符合目标时：{"found":false,"ambiguous":true,"bbox":null}。不要猜测不可见目标。')
