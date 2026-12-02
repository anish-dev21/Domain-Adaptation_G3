def coral_loss(source, target):
    """Deep CORAL loss (Sun & Saenko, 2016, Eq. 1-3)."""
    d = source.shape[1]

    def covariance(x):
        n = x.shape[0]
        xc = x - x.mean(0, keepdim=True)     # subtract each column's mean
        return xc.T @ xc / (n - 1)           # [d, d]

    cs = covariance(source)
    ct = covariance(target)
    return ((cs - ct) ** 2).sum() / (4 * d * d)
