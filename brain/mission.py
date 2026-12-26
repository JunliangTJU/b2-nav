"""同一仿真会话的顺序任务。只有接近、停车和视觉验收全部通过才放行下一步。"""
from copy import deepcopy


def configure_target(task, spec, *, remember=False, reference=None):
    """每步传入独立的检测配置，防止上一个目标的阈值影响下一个目标。"""
    category = spec['target_category']
    task.color = spec['target_color']
    task.target_category = category
    task.data.update(task_spec=spec, target_category=category, color=task.color)
    if remember or 'relation' in spec or 'same_instance_as_step' in spec:
        if (category, task.color) != ('dolly', 'blue'):
            raise ValueError('当前只支持蓝色运输小车的跨站记忆')
        if 'same_instance_as_step' in spec:
            if (not reference or reference['source_step'] != spec['same_instance_as_step']
                    or reference['target_category'] != category or reference['target_color'] != task.color):
                raise ValueError('缺少同类别同颜色的已确认实例')
            task.data.update(instance_mode='revisit', instance_reference=deepcopy(reference))
        else:
            task.data.update(instance_mode='acquire')
        task.data.update(instance_observations=[])
    if category != 'box':
        task.config.update(max_depth_m=12.0, verification_frame_budget=6,
                           initial_association_m=0.3 if category == 'dolly' else 0.15,
                           target_height_range_m=[0.03, 3.0],
                           verification_association_m=0.8 if category == 'forklift' else 0.4,
                           verification_max_distance_m=2.1 if category == 'forklift' else 1.25)
        task.config['approach']['standoff_m'] = 1.5 if category == 'forklift' else 0.85


class Mission:
    """按序管理已校验的计划，记录每步证据，不接受模型提交的导航坐标。"""

    def __init__(self, steps, metadata):
        if not steps:
            raise ValueError('任务计划不能为空')
        self.sources = set()
        for i, spec in enumerate(steps, 1):
            if 'same_instance_as_step' in spec:
                ref = spec['same_instance_as_step']
                if type(ref) is not int or not 1 <= ref < i:
                    raise ValueError('只能引用已在前面列出的站点')
                source = steps[ref-1]
                if ('same_instance_as_step' in source or 'relation' in spec
                        or any((x['target_category'], x['target_color']) != ('dolly', 'blue')
                               for x in (source, spec))):
                    raise ValueError('无效的跨站实例引用')
                self.sources.add(ref)
        self.data = metadata
        self.data.pop('instance_memory', None)
        if self.sources:
            self.data['instance_memory'] = {}
        self.data.update(state='PLANNED', completed_steps=0, steps=[
            dict(index=i, spec=deepcopy(spec), state='PENDING') for i, spec in enumerate(steps, 1)
        ])

    def begin(self, task):
        if self.data['state'] != 'PLANNED':
            raise RuntimeError('当前计划不可启动新步骤')
        step = self.data['steps'][self.data['completed_steps']]
        ref = step['spec'].get('same_instance_as_step')
        reference = None
        if ref is not None:
            source = self.data['steps'][ref-1]
            reference = self.data['instance_memory'].get(str(ref))
            if (source['state'] != 'SUCCEEDED' or not reference
                    or source['task_id'] != reference['source_task_id']):
                raise RuntimeError('不能回访未确认的实例')
        configure_target(task, step['spec'], remember=step['index'] in self.sources, reference=reference)
        if task.data.get('instance_mode') and step['index'] > 1:
            previous = self.data['steps'][step['index']-2]['semantic_task']
            task.data['observe_after_frame'] = max(c['rendering_frame'] for c in previous['verification_checks'])
        step.update(state='RUNNING', task_id=task.data['task_id'])
        self.data.update(state='RUNNING', active_step=step['index'])
        task.data.update(step_index=step['index'], step_count=len(self.data['steps']))
        # 单步完整证据仍在顶层 semantic_task，保留历史结果接口。
        if len(self.data['steps']) > 1:
            step['semantic_task'] = task.data

    def finish(self, task, navigation, stop_check, trajectory):
        if self.data['state'] != 'RUNNING':
            raise RuntimeError('没有运行中的步骤')
        step = self.data['steps'][self.data['completed_steps']]
        if task.data['task_id'] != step['task_id']:
            raise RuntimeError('语义任务与当前步骤不一致')
        checks = task.data.get('verification_checks', [])
        ok = (task.data['state'] == 'SUCCEEDED' and navigation['state'] == 'SUCCEEDED'
              and navigation.get('task_id')
              and task.data.get('navigation_task_id') == navigation['task_id']
              and stop_check['passed'] and len(checks) == 3 and all(c['ok'] for c in checks)
              and len({c['rendering_frame'] for c in checks}) == 3)
        reason = task.data.get('reason')
        if not ok and (task.data['state'] == 'SUCCEEDED' or not reason):
            reason = 'STEP_EVIDENCE_MISMATCH'
        if ok and (step['index'] in self.sources or 'same_instance_as_step' in step['spec']
                   or 'relation' in step['spec']):
            from perception.instances import confirmed_instance
            try:
                ref = step['spec'].get('same_instance_as_step')
                if ref is not None and task.data.get('instance_reference') != self.data['instance_memory'][str(ref)]:
                    raise ValueError('实例引用与已保存记录不符')
                if checks != task.verification_checks():
                    raise ValueError('复核证据与当前帧不一致')
                evidence = confirmed_instance(task)
            except (ValueError, KeyError, OSError, IndexError, TypeError):
                ok, reason = False, 'INSTANCE_EVIDENCE_MISMATCH'
            else:
                if step['index'] in self.sources:
                    self.data['instance_memory'][str(step['index'])] = deepcopy(evidence)
                elif ref is not None:
                    step['reidentified'] = dict(source_step=ref, evidence=evidence)
        step.update(execution=navigation, stop_check=stop_check,
                    state='SUCCEEDED' if ok else 'FAILED', reason=reason)
        if len(self.data['steps']) > 1:
            step['trajectory_samples'] = list(trajectory)
        if not ok:
            self.data.update(state='FAILED', reason=reason)
            return False
        self.data['completed_steps'] += 1
        self.data['state'] = ('SUCCEEDED' if self.data['completed_steps'] == len(self.data['steps'])
                              else 'PLANNED')
        return True

    @staticmethod
    def abort(data, reason):
        """保留之前成功的证据与未执行的 PENDING 项。"""
        data.update(state='FAILED', reason=reason)
        for step in data.get('steps', []):
            if step['state'] == 'RUNNING':
                step.update(state='FAILED', reason=reason)
