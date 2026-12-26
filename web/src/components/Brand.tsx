/** AORYU brand mark/lockup. */
import { useEffect, useState, type CSSProperties } from 'react';

export function Brand({ variant, height, decorative = false, className = '' }: {
    variant: 'mark' | 'lockup';
    height: number;
    decorative?: boolean;
    className?: string;
}) {
    const [failed, setFailed] = useState(false);
    // Use the AORYU banner/logo shipped in web/public/brand.
    const src = '/brand/aoryu-banner.png';
    useEffect(() => setFailed(false), [src]);
    const width = variant === 'mark' ? height : Math.round(height * 3.2);
    const style = { width, height, objectFit: 'contain' } as CSSProperties;
    return <span className={`brand brand--${variant} ${className}`} style={{ display: 'inline-flex', alignItems: 'center' }} role={decorative ? undefined : 'img'} aria-label={decorative ? undefined : 'AORYU'} aria-hidden={decorative || undefined}>
    {!failed
      ? <img className="brand__img" src={src} width={width} height={height} style={style} alt="" onError={() => setFailed(true)} />
      : <span className="brand__fallback" aria-hidden="true" style={{ fontWeight: 700, letterSpacing: '0.08em' }}>{variant === 'mark' ? 'A' : 'AORYU'}</span>}
  </span>;
}
