"""Task-aware novelty curriculum with identical training/evaluation prompts.

Prepared for a separate, frozen follow-up. Does not modify active v2 rewards.
"""
import math
from molrl.canonical_curriculum import CanonicalTaskAPI
from molrl.prompt_diagnostic import PromptDiagnosticAPI,VARIANTS


class TaskAwareAPI(CanonicalTaskAPI):
    def __init__(self,protocol):
        super().__init__(protocol)
        self.variant=protocol['prompt_variant']
        if self.variant not in VARIANTS:raise ValueError('Undeclared prompt variant')
        self.prompt_builder=PromptDiagnosticAPI(protocol,development_only=False)

    @staticmethod
    def original_stage(stage):
        if stage.startswith(('valid_','soft_')):return 'qual_'+stage.split('_',1)[1]
        if stage.startswith('task_'):return 'qual_'+stage[5:]
        if stage.startswith('qual_'):return stage
        raise ValueError('Task-aware stages require original property constraints')

    def task(self,stage):
        return super().task(self.original_stage(stage))

    def prompt(self,stage,history,evaluation=False):
        # Reward stage is deliberately absent from the prompt; target constraints
        # and feedback remain exactly the original task throughout the curriculum.
        return self.prompt_builder.prompt(self.variant+'__'+self.original_stage(stage),history,True)

    def score(self,raw,history,stage):
        row=super().score(raw,history,stage)
        if row['valid']:
            task=self.task(stage)
            violation=sum(max(c.minimum-row['descriptors'][c.property],0.,
                              row['descriptors'][c.property]-c.maximum)/max(c.maximum-c.minimum,1.)
                          for c in task.constraints)
            proximity=round(math.exp(-violation),12)
        else:proximity=0.
        if stage.startswith('valid_'):
            reward=float(row['is_new_molecule'])
            mode='first-seen valid canonical molecule, ignoring qualification for training reward'
        elif stage.startswith('soft_'):
            reward=round(.1+.9*proximity,12) if row['is_new_molecule'] else 0.
            mode='first-seen valid canonical molecule times(.1+.9*exp(-normalized constraint violation))'
        else:
            reward=row['reward']
            mode='every qualifying output' if stage.startswith('task_') else 'first-seen qualifying canonical molecule'
        return dict(row,reward=reward,constraint_proximity=proximity,training_reward_scope=mode)


def schedule(task_ids,staged):
    """Eighteen updates:3 valid,3 soft,12 hard; control18 hard."""
    if len(task_ids)!=3:raise ValueError('Require the original three development tasks')
    if staged:
        return (['valid_'+t for t in task_ids]+['soft_'+t for t in task_ids]+
                ['qual_'+t for t in task_ids]*4)
    return ['qual_'+t for t in task_ids]*6
