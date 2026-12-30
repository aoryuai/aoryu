//! Laboratório de quantização extrema. Não altera o caminho de inferência por padrão.
//! Mede compressão, reconstrução e impacto no produto escalar antes de qualquer integração.
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryMode { Sign1, Ternary2 }

#[derive(Debug, Clone)]
pub struct BinaryTensor {
    pub bits: Vec<u8>,
    pub scales: Vec<f32>,
    pub len: usize,
    pub group: usize,
    pub mode: BinaryMode,
}

impl BinaryTensor {
    pub fn quantize(values: &[f32], group: usize, mode: BinaryMode) -> Self {
        assert!(group > 0);
        let mut bits=vec![0u8; match mode { BinaryMode::Sign1 => (values.len()+7)/8, BinaryMode::Ternary2 => (values.len()*2+7)/8 }];
        let mut scales=Vec::new();
        for (gi, chunk) in values.chunks(group).enumerate() {
            let scale=match mode { BinaryMode::Sign1 => chunk.iter().map(|x|x.abs()).sum::<f32>()/(chunk.len().max(1) as f32), BinaryMode::Ternary2 => chunk.iter().map(|x|x.abs()).fold(0.0,f32::max).max(1e-12)/1.0 };
            scales.push(scale.max(1e-12));
            for (j,&x) in chunk.iter().enumerate() {
                let idx=gi*group+j;
                match mode {
                    BinaryMode::Sign1 => if x>=0.0 { bits[idx/8] |= 1<<(idx%8); },
                    BinaryMode::Ternary2 => { let q=if x>scale*0.5 {2u8} else if x< -scale*0.5 {0u8} else {1u8}; let p=idx*2; bits[p/8] |= q<< (p%8); }
                }
            }
        }
        Self { bits, scales, len:values.len(), group, mode }
    }
    pub fn decode(&self) -> Vec<f32> {
        let mut out=vec![0.0;self.len];
        for i in 0..self.len { let q=match self.mode { BinaryMode::Sign1 => if (self.bits[i/8]>>(i%8))&1==1 {1.0}else{-1.0}, BinaryMode::Ternary2 => { let p=i*2; match (self.bits[p/8]>>(p%8))&3 {0=>-1.0,1=>0.0,_=>1.0} } }; out[i]=q*self.scales[i/self.group]; }
        out
    }
    pub fn bytes(&self)->usize { self.bits.len()+self.scales.len()*4 }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ErrorReport { pub mse:f64, pub max_abs:f32, pub cosine:f64, pub dot_rel_error:f64 }
pub fn compare(reference:&[f32], approx:&[f32], probe:&[f32])->ErrorReport {
    assert_eq!(reference.len(),approx.len()); assert_eq!(reference.len(),probe.len());
    let mut se=0.0f64; let mut max=0.0f32; let mut aa=0.0f64; let mut bb=0.0f64; let mut ab=0.0f64; let mut da=0.0f32; let mut db=0.0f32;
    for i in 0..reference.len() { let e=reference[i]-approx[i]; se+=(e as f64)*(e as f64); max=max.max(e.abs()); aa+=(reference[i] as f64).powi(2); bb+=(approx[i] as f64).powi(2); ab+=reference[i] as f64*approx[i] as f64; da+=reference[i]*probe[i]; db+=approx[i]*probe[i]; }
    ErrorReport { mse:se/reference.len().max(1) as f64, max_abs:max, cosine:ab/(aa.sqrt()*bb.sqrt()).max(1e-12), dot_rel_error:((da-db) as f64)/(da.abs() as f64).max(1e-12) }
}

#[cfg(test)]
mod tests {
 use super::*;
 #[test] fn bit_roundtrip_preserves_length() { let x=(0..19).map(|i|i as f32-9.0).collect::<Vec<_>>(); let q=BinaryTensor::quantize(&x,8,BinaryMode::Sign1); assert_eq!(q.decode().len(),x.len()); assert_eq!(q.bits.len(),3); }
 #[test] fn binary_is_smaller_than_f32() { let x=(0..4096).map(|i|((i*17%101) as f32-50.0)/10.0).collect::<Vec<_>>(); let q=BinaryTensor::quantize(&x,64,BinaryMode::Sign1); assert!(q.bytes()*8 < x.len()*32); }
 #[test] fn ternary_report_is_finite_and_compressed() { let x=(0..1024).map(|i|((i as f32)*0.013).sin()).collect::<Vec<_>>(); let p=vec![1.0;1024]; let a=compare(&x,&BinaryTensor::quantize(&x,64,BinaryMode::Sign1).decode(),&p); let bq=BinaryTensor::quantize(&x,64,BinaryMode::Ternary2); let b=compare(&x,&bq.decode(),&p); assert!(a.mse.is_finite() && b.mse.is_finite() && b.cosine.is_finite()); assert!(bq.bytes()*4 < x.len()*32); }
}
