import unittest
from wire import *
class Transport(unittest.TestCase):
 def test_header(self):self.assertEqual(HEADER.size,20)
 def test_change(self):self.assertEqual(change(bytes([0,3,250]),bytes([1,7,250])),bytes([1,4,0]))
 def test_dimension(self):
    with self.assertRaises(ValueError):stream([b'11'],2,3)
 def test_missing(self):
    b=HEADER.pack(b'MA',1,1,2,1,2,3,0)+zlib.compress(b'\x00');self.assertEqual(unpack_packet(b,{}),(2,None))
 def test_round_trip(self):
    b=b'\xaf';wire=HEADER.pack(b'MA',1,0,0,-1,2,4,zlib.crc32(b))+zlib.compress(b);self.assertEqual(unpack_packet(wire,{}),(0,b))
 def test_damaged(self):
    with self.assertRaises(ValueError):unpack_packet(HEADER.pack(b'MA',1,0,0,-1,2,4,0)+zlib.compress(b'x'),{})
 def test_burst(self):self.assertEqual([t for t in range(31)if dropped(t,'burst')],[7,8,9])
 def test_deltas_after_loss(self):
    f=[b'\x55'*900 for _ in range(32)];o=stream(f,72,100);self.assertGreater(o['burst']['D']['missing_reference'],0);self.assertEqual(o['burst']['A']['accepted'],o['burst']['K']['accepted'])
 def test_fallback(self):
    rng=np.random.default_rng(1);f=[rng.bytes(400)for _ in range(16)];o=stream(f,80,40);self.assertGreater(o['clean']['C']['keys'],1);self.assertEqual(o['clean']['A']['ack_bytes'],128)
 def test_short(self):
    f=[bytes([1])];o=stream(f,3,2);self.assertTrue(all(r['accepted']==1 and r['keys']==1 for s in o.values()for r in s.values()))
 def test_savings(self):
    rng=np.random.default_rng(13);f=[rng.bytes(512)]*18;o=stream(f,64,64);self.assertLess(o['clean']['A']['forward_bytes']+o['clean']['A']['ack_bytes'],o['clean']['K']['forward_bytes'])

