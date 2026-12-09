"""Development-only prompt variants for a matched, no-training diagnostic.

Prepared while the two fixed primary workers run; importing this allocates no GPU.
All variants retain strict molecular scoring and the full previous-output history.
"""
import json
from molrl.canonical_curriculum import CanonicalTaskAPI

VARIANTS=('train_wording','eval_wording','smiles_first','smiles_grounded','compact')


class PromptDiagnosticAPI(CanonicalTaskAPI):
    def __init__(self,protocol,development_only=True):
        super().__init__(protocol)
        self.development_only=development_only

    def decode_stage(self,stage):
        variant,base=stage.split('__',1)
        if variant not in VARIANTS or not base.startswith('qual_'):
            raise ValueError('Expected a declared prompt variant and qualification task')
        return variant,base

    def task(self,stage):
        _,base=self.decode_stage(stage)
        task=super().task(base)
        if self.development_only and task.split!='development':
            raise ValueError('Prompt selection may only use development tasks')
        return task

    def prompt(self,stage,history,evaluation=False):
        variant,_=self.decode_stage(stage)
        if variant in ['train_wording','eval_wording']:
            return super().prompt(stage,history,variant=='eval_wording')
        if variant=='smiles_first':
            return super().prompt(stage,history,True).replace(
                'Propose one new valid molecule that has not appeared in the history.',
                'Return one RDKit-valid SMILES string for a new canonical molecule absent from the history.',1)
        if variant=='smiles_grounded':
            text=super().prompt(stage,history,True).removesuffix('\nNext SMILES:')
            return (text+'\nSMILES syntax reminder: CO is valid SMILES for methanol; CH3OH is a condensed formula, not valid SMILES. '
                    'Return a SMILES representation, not a formula or molecule name.\nNext SMILES:')
        task=self.task(stage);annotated=[]
        for raw in history:
            row=self.describe(raw,stage)
            entry=dict(output=raw,valid=row['valid'],canonical=row['canonical_smiles'],qualifies=row['constraints_satisfied'])
            if row['valid']:
                entry['properties']={c.property:round(row['descriptors'][c.property],4) for c in task.constraints}
            annotated.append(entry)
        return (task.prompt()+'\nThe complete molecule must be different from every previous valid molecule, including off-spec ones. '
                'Different SMILES encodings of the same molecule are repeats. Reusing fragments is allowed. Acyclic molecules are allowed. '
                'Use short valid SMILES, for example CO rather than the invalid condensed formula CH3OH; avoid long repetitive chains. '
                'Return only the next SMILES, with no prose.\nAll previous outputs and measured feedback: '
                +json.dumps(annotated,separators=(',',':'))+'\nNext SMILES:')

