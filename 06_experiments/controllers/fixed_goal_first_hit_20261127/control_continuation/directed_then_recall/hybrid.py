"""A fixed early directed phase, with the original exploration route memory as fallback."""
from policy import RouteLibrary


class DirectedRecall(RouteLibrary):
    def __init__(self,*args,modal=None,**kwargs):
        self.modal=modal
        super().__init__(*args,**kwargs)

    def begin(self):
        super().begin()
        self.surrogate=0

    def choose(self,feature,state,winner,goal,remaining,fallback):
        if self.modal is not None:
            fallback=int(self.modal[state])
            if winner==self.surrogate:
                self.surrogate=(self.surrogate+1)%self.goals
                self.cursor=None
            goal=self.surrogate
        if remaining>192:
            self.previous=(state,int(fallback))
            return int(fallback)
        return super().choose(feature,state,winner,goal,remaining,fallback)
