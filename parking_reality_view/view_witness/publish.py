"""Create aggregate tables without original photos, local observations or ground-truth rows."""
from record import read, write, PUBLIC, LAB, program, digest
from tables import sheets
import json

INCLUDE=('seal','results','cross-check','partition','panels-seal','site','site-check','place',
         'playback','local-check','limits','replay')
BLOCK=('data:image/', 'raw_video', 'by_camera_xyxy', 'slot_id', 'track_id', 'phone_number',
       'file_name','xywh','_private','private.json','private.html','crop_xy','image_id',
       'appdata','c:/users','c:\\', '://', '/users/','jpeg','mp4','frame_id','car_id')


def scan(data):
    z=json.dumps(data,ensure_ascii=False,allow_nan=False).lower()
    bad=[k for k in BLOCK if k in z]
    if bad:raise ValueError('Unexpected detail in exports '+str(bad))


def verify_provenance(data):
    lock=data['panels-seal']
    before=data['seal']
    assert data['site']['parent']==data['site-check']['parent']==data['place']['site_parent']==lock['sealed']
    assert data['playback']['primary']==lock['sealed']
    assert data['results']['sealed']==data['partition']['source']==before['sealed']
    assert data['cross-check']['sealed']==data['place']['parent']==before['sealed']
    assert data['site']['code']==program('site_score.py')
    assert data['site-check']['code']==program('CONTROL_ko.md','site_control.py')
    assert data['cross-check']['program']==program('countercheck.py','CONTROL_ko.md')
    assert data['place']['program']==program('place_control.py','PLACE_ko.md')
    assert data['results']['scoring_code']==program('cars.py','grade.py','BREAKDOWN_ko.md')
    assert data['partition']['program']==program('partition_check.py')
    assert data['replay']['program']==program('replay.py')
    assert data['replay']['all_equal'] and data['replay']['site']['parent']==lock['sealed']
    assert data['replay']['public']['parent']==before['sealed']
    assert data['limits']['parent']==lock['sealed']
    assert data['limits']['code']==program('limits.py','LIMITS_ko.md')
    assert before['program']==program('witness.py','predict.py','record.py','PROTOCOL_ko.md')
    assert lock['code']==program('site_run.py','witness.py','record.py','LOCAL_ko.md')
    assert not data['local-check']['corrupt'] and not data['local-check']['network_requests']


def aggregate():
    data={k:read(LAB/(k+'.json')) for k in INCLUDE}
    verify_provenance(data)
    if (data['panels-seal']['sealed']!=digest(LAB/'panels-private.json')
            or data['seal']['sealed']!=digest(LAB/'frozen-private.json')
            or data['partition']['results']!=digest(LAB/'results.json')):
        raise ValueError('Locked observations differ')
    data['scope']=dict(base='aac16241610f88d645df712fce2b07abb002b0e7',mode='development',
       production=False,initial_count_used=False,physical_positions=None,facility_count=None,vehicle_identity=None,
       site_camera_correspondences_validated=0,manual_setup=False,field_labels_used_only_for_scoring=True,
       weight_training=False,raw_frames_in_public_files=False,
       exposure='image-or-panel counts and occupied location union are different quantities',
       methods={'A':'primary', 'B':'all unambiguous secondary candidates on local repeated positions',
                'C':'other camera has primary', 'D':'other camera has primary or unambiguous secondary',
                'E':'same screen and time budget as D ranked by first 15 days local support',
                'Cpast':'C excluding later recorded minutes','Dpast':'D excluding later recorded minutes',
                'Dsame':'D for equal recorded minute'})
    scan(data)
    return data


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    data=aggregate()
    PUBLIC.mkdir(exist_ok=True)
    write(PUBLIC/'metrics.json',data,replace=True)
    for file,body in sheets(data).items():
        (PUBLIC/file).write_bytes(body.encode('utf8'))
        print(file,len(body.splitlines())-1)
