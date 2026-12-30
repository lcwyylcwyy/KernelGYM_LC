from pause import *
def validate():
    sealed()
    from kernel import bridge_grade,dual_general,wr2_review
    assert bridge_grade.ROOT==dual_general.ROOT==D and dual_general.RUN==R
    assert not dual_general.eligible() & bridge_grade.TASKS.keys()
    assert len(dual_general.eligible())==3940
    print('r3 validated',len(wr2_review.bank_spec()['rows']),flush=True)
if __name__=='__main__':validate()
