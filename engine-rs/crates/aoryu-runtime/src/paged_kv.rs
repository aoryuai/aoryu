use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SeqId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockId(pub usize);

#[derive(Debug, Clone)]
pub struct KvPage {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub used: usize,
}

impl KvPage {
    pub fn new(block_tokens: usize, kv_dim: usize) -> Self {
        Self { k: vec![0.0; block_tokens * kv_dim], v: vec![0.0; block_tokens * kv_dim], used: 0 }
    }
}

#[derive(Debug)]
pub struct BlockAllocator {
    block_tokens: usize,
    kv_dim: usize,
    free: Vec<BlockId>,
    pages: Vec<Option<KvPage>>,
}

impl BlockAllocator {
    pub fn new(capacity_blocks: usize, block_tokens: usize, kv_dim: usize) -> Self {
        let mut pages = Vec::with_capacity(capacity_blocks);
        let mut free = Vec::with_capacity(capacity_blocks);
        for i in 0..capacity_blocks {
            pages.push(Some(KvPage::new(block_tokens, kv_dim)));
            free.push(BlockId(i));
        }
        Self { block_tokens, kv_dim, free, pages }
    }
    pub fn alloc(&mut self) -> Option<BlockId> { self.free.pop() }
    pub fn free(&mut self, id: BlockId) {
        if let Some(p) = self.pages.get_mut(id.0).and_then(|p| p.as_mut()) {
            p.used = 0;
            p.k.fill(0.0);
            p.v.fill(0.0);
        }
        self.free.push(id);
    }
    pub fn page_mut(&mut self, id: BlockId) -> Option<&mut KvPage> { self.pages.get_mut(id.0).and_then(|p| p.as_mut()) }
    pub fn page(&self, id: BlockId) -> Option<&KvPage> { self.pages.get(id.0).and_then(|p| p.as_ref()) }
    pub fn block_tokens(&self) -> usize { self.block_tokens }
    pub fn kv_dim(&self) -> usize { self.kv_dim }
    pub fn free_count(&self) -> usize { self.free.len() }
}

#[derive(Debug, Clone)]
pub struct SeqState {
    pub id: SeqId,
    pub prompt_tokens: Vec<u32>,
    pub generated: Vec<u32>,
    pub pos: usize,
    pub blocks: Vec<BlockId>,
    pub finished: bool,
}
impl SeqState {
    pub fn new(id: SeqId, prompt_tokens: Vec<u32>) -> Self {
        Self { id, prompt_tokens, generated: Vec::new(), pos: 0, blocks: Vec::new(), finished: false }
    }
    pub fn total_tokens(&self) -> usize { self.prompt_tokens.len() + self.generated.len() }
}

#[derive(Debug)]
pub struct BatchScheduler {
    pub waiting: VecDeque<SeqState>,
    pub running: Vec<SeqState>,
    pub max_batch: usize,
    pub max_tokens: usize,
}
impl BatchScheduler {
    pub fn new(max_batch: usize, max_tokens: usize) -> Self {
        Self { waiting: VecDeque::new(), running: Vec::new(), max_batch, max_tokens }
    }
    pub fn add(&mut self, seq: SeqState) { self.waiting.push_back(seq); }
    pub fn schedule(&mut self) {
        while self.running.len() < self.max_batch {
            let Some(seq) = self.waiting.pop_front() else { break; };
            self.running.push(seq);
        }
    }
    pub fn finish_seq(&mut self, id: SeqId) { self.running.retain(|s| s.id != id); }
    pub fn has_work(&self) -> bool { !self.running.is_empty() || !self.waiting.is_empty() }
}

/// Simple per-layer paged KV store (single-sequence compatible).
#[derive(Debug)]
pub struct PagedKv {
    pub alloc: BlockAllocator,
    blocks: Vec<BlockId>,
}

impl PagedKv {
    pub fn new(capacity_blocks: usize, block_tokens: usize, kv_dim: usize) -> Self {
        Self { alloc: BlockAllocator::new(capacity_blocks, block_tokens, kv_dim), blocks: Vec::new() }
    }
    pub fn ensure_pos(&mut self, pos: usize) -> Result<(), &'static str> {
        let bt = self.alloc.block_tokens();
        let needed = (pos / bt) + 1;
        while self.blocks.len() < needed {
            let b = self.alloc.alloc().ok_or("paged kv out of blocks")?;
            self.blocks.push(b);
        }
        Ok(())
    }
    pub fn write_kv(&mut self, pos: usize, k: &[f32], v: &[f32]) {
        let bt = self.alloc.block_tokens();
        let kv_dim = self.alloc.kv_dim();
        let bi = pos / bt;
        let off = (pos % bt) * kv_dim;
        if let Some(block_id) = self.blocks.get(bi).copied() {
            if let Some(page) = self.alloc.page_mut(block_id) {
                let n = k.len().min(kv_dim);
                page.k[off..off + n].copy_from_slice(&k[..n]);
                let n = v.len().min(kv_dim);
                page.v[off..off + n].copy_from_slice(&v[..n]);
                let used = off + kv_dim;
                if used > page.used { page.used = used; }
            }
        }
    }
    pub fn read_k(&self, pos: usize, dim: usize) -> Vec<f32> {
        let bt = self.alloc.block_tokens();
        let kv_dim = self.alloc.kv_dim();
        let bi = pos / bt;
        let off = (pos % bt) * kv_dim;
        if let Some(block_id) = self.blocks.get(bi).copied() {
            if let Some(page) = self.alloc.page(block_id) {
                let end = (off + dim).min(page.k.len());
                return page.k[off..end].to_vec();
            }
        }
        vec![0.0; dim]
    }
    pub fn read_v(&self, pos: usize, dim: usize) -> Vec<f32> {
        let bt = self.alloc.block_tokens();
        let kv_dim = self.alloc.kv_dim();
        let bi = pos / bt;
        let off = (pos % bt) * kv_dim;
        if let Some(block_id) = self.blocks.get(bi).copied() {
            if let Some(page) = self.alloc.page(block_id) {
                let end = (off + dim).min(page.v.len());
                return page.v[off..end].to_vec();
            }
        }
        vec![0.0; dim]
    }
}
