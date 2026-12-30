

/// Página KV comprimida independente do caminho F32 legado.
/// A escala é por página e por matriz (K/V), preservando zero e evitando alocação F32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvQuant { Int8, Int4 }

#[derive(Debug, Clone)]
pub struct CompressedKvPage {
    pub k: Vec<u8>,
    pub v: Vec<u8>,
    pub k_scale: f32,
    pub v_scale: f32,
    pub used: usize,
    pub quant: KvQuant,
}

impl CompressedKvPage {
    pub fn from_f32(k: &[f32], v: &[f32], quant: KvQuant) -> Self {
        assert_eq!(k.len(), v.len());
        let scale = |x: &[f32]| x.iter().fold(0.0f32, |m, z| m.max(z.abs())).max(1e-12) / match quant { KvQuant::Int8=>127.0, KvQuant::Int4=>7.0 };
        let k_scale=scale(k); let v_scale=scale(v);
        let pack = |x: &[f32], s: f32| -> Vec<u8> { match quant { KvQuant::Int8 => x.iter().map(|z| (z/s).round().clamp(-127.0,127.0) as i8 as u8).collect(), KvQuant::Int4 => { let mut out=Vec::with_capacity((x.len()+1)/2); for pair in x.chunks(2) { let a=(pair[0]/s).round().clamp(-8.0,7.0) as i8 as u8 & 0x0f; let b=if pair.len()>1 {(pair[1]/s).round().clamp(-8.0,7.0) as i8 as u8 & 0x0f} else {0}; out.push(a | (b<<4)); } out } } };
        Self { k:pack(k,k_scale), v:pack(v,v_scale), k_scale, v_scale, used:k.len(), quant }
    }
    pub fn decode_k(&self) -> Vec<f32> { self.decode(&self.k,self.k_scale) }
    pub fn decode_v(&self) -> Vec<f32> { self.decode(&self.v,self.v_scale) }
    fn decode(&self, data:&[u8], scale:f32) -> Vec<f32> { match self.quant { KvQuant::Int8=>data.iter().map(|x| (*x as i8) as f32*scale).collect(), KvQuant::Int4=>data.iter().flat_map(|x| { let a=(x&15) as i8; let b=((x>>4)&15) as i8; let a=if a>=8 {a-16}else{a}; let b=if b>=8 {b-16}else{b}; [a as f32*scale,b as f32*scale] }).take(self.used).collect() } }
    pub fn bytes(&self) -> usize { self.k.len()+self.v.len()+8 }
}

#[cfg(test)]
mod compressed_tests {
    use super::*;
    fn max_err(a:&[f32],b:&[f32])->f32 { a.iter().zip(b).map(|(x,y)|(x-y).abs()).fold(0.0,f32::max) }
    #[test] fn int8_is_close() { let x=(0..257).map(|i| (i as f32-128.0)*0.031).collect::<Vec<_>>(); let p=CompressedKvPage::from_f32(&x,&x,KvQuant::Int8); assert!(max_err(&x,&p.decode_k())<0.02); assert!(p.bytes()<x.len()*8); }
    #[test] fn int4_reduces_storage_and_is_bounded() { let x=(0..257).map(|i| (i as f32-128.0)*0.031).collect::<Vec<_>>(); let p=CompressedKvPage::from_f32(&x,&x,KvQuant::Int4); assert!(max_err(&x,&p.decode_k())<0.4); assert!(p.bytes()<x.len()*3); }
}
