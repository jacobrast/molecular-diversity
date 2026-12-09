"""A connected monocycle grammar. Syntax is enforced; novelty is never enforced."""

import random
from molrl.novelty20 import parse_episode

CHARS=('C','N','O','S','1','\n')


class RingGrammar:
    def __init__(self,lines=20,minimum=3,maximum=10):
        self.lines=lines;self.minimum=minimum;self.maximum=maximum
        self.completed=0;self.atoms=0;self.phase='start'

    @property
    def done(self):return self.completed==self.lines

    def allowed(self):
        if self.done:return []
        if self.phase=='start':return [0,1,2,3]
        if self.phase=='open':return [4]
        if self.phase=='end':return [5]
        if self.atoms<self.minimum:return [0,1,2,3]
        if self.atoms>=self.maximum:return [4]
        return [0,1,2,3,4]

    def step(self,choice):
        assert choice in self.allowed(),(choice,self.phase,self.atoms)
        if self.phase=='start':self.atoms=1;self.phase='open'
        elif self.phase=='open':self.phase='atoms'
        elif self.phase=='end':self.completed+=1;self.atoms=0;self.phase='start'
        elif choice==4:self.phase='end'
        else:self.atoms+=1
        return CHARS[choice]


def uniform_episode(seed):
    rng=random.Random(seed);grammar=RingGrammar();text='';actions=[];masks=[]
    while not grammar.done:
        allowed=grammar.allowed();choice=rng.choice(allowed)
        masks.append(allowed);actions.append(choice);text+=grammar.step(choice)
    return dict(seed=seed,actions=actions,allowed_indices=masks,**parse_episode(text))
