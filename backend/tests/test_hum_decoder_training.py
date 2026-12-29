from app.hum_decoder_training import interval_targets


def test_mixed_pitch_interval_is_not_given_a_single_confident_target():
    labels=[{'pitch':59,'start':0.,'end':.1},{'pitch':57,'start':.1,'end':.4}]
    targets,mask=interval_targets([(0.,.4),(.1,.4)],[45.,45.],labels)
    assert mask.tolist()==[False,True]
    assert targets[1]==1


def test_repeated_same_pitch_intervals_can_share_a_pitch_target():
    labels=[{'pitch':60,'start':0.,'end':.2},{'pitch':60,'start':.2,'end':.4}]
    targets,mask=interval_targets([(0.,.4)],[48.],labels)
    assert mask.tolist()==[True]
    assert targets.tolist()==[1]
