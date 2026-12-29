"""Optional re-download of the public Figshare v1 data, with a checksum guard."""
from pathlib import Path
from hashlib import md5
from urllib.request import urlopen
p=Path(__file__).resolve().parent/'data'/'ChargingRecords.csv'
expected='09522f5d04d44a18548ac82c2b993663'
if p.exists():
    if md5(p.read_bytes()).hexdigest()!=expected:
        raise ValueError('Existing file has another checksum. Save it separately first.')
    print('File already present. MD5 OK.')
else:
    with urlopen('https://ndownloader.figshare.com/files/39952252',timeout=90) as res:
        data=res.read()
    if md5(data).hexdigest()!=expected: raise ValueError('Unexpected download')
    p.parent.mkdir(exist_ok=True)
    p.write_bytes(data)
    print('Downloaded ChargingRecords.csv. MD5 OK.')
