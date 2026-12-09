"""Inference-only ring grammar for an explicit fixed-size transfer diagnostic."""
from molrl.ring_grammar import RingGrammar,CHARS


class RingMask:
    def __init__(self,prefix_length,token_ids,minimum=10,maximum=10,epsilon=0.):
        self.prefix_length=prefix_length;self.token_ids=token_ids;self.reverse={v:i for i,v in enumerate(token_ids)}
        self.grammar=RingGrammar(minimum=minimum,maximum=maximum);self.processed=0;self.epsilon=epsilon

    def __call__(self,input_ids,scores):
        import torch
        assert input_ids.shape[0]==1
        for token in input_ids[0,self.prefix_length+self.processed:].tolist():
            self.grammar.step(self.reverse[token]);self.processed+=1
        allowed=self.grammar.allowed();assert allowed
        ids=torch.tensor([self.token_ids[i] for i in allowed],device=scores.device)
        p=torch.softmax(scores.index_select(-1,ids).float(),-1)
        p=(1-self.epsilon)*p+self.epsilon/len(allowed)
        out=torch.full_like(scores,-float('inf'))
        out[:,ids]=p.log().to(scores.dtype)
        return out


class TwentyLines:
    def __init__(self,prefix_length,newline_id):self.prefix_length=prefix_length;self.newline_id=newline_id
    def __call__(self,input_ids,scores,**kwargs):
        return (input_ids[:,self.prefix_length:]==self.newline_id).sum(-1)>=20
