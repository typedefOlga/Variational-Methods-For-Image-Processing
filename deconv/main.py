import numpy as np
import argparse
import skimage.io as skio
from scipy.signal import convolve2d

def psnr(img1, img2):
    m = float(np.mean((img1.astype('float') - img2.astype('float')) ** 2))
    if m == 0:
        return float('inf')
    return 10 * np.log10(255 * 255 / m)

def shift(image, x_shift, y_shift):
    padded = np.pad(image, ((max(0, y_shift), max(0, -y_shift)), 
                            (max(0, x_shift), max(0, -x_shift))), mode='edge')
    return padded[max(0, -y_shift):padded.shape[0] - max(0, y_shift),
                  max(0, -x_shift):padded.shape[1] - max(0, x_shift)]

def tgv(image, Q, noise_level):
    alpha1 = 0.1 * noise_level
    alpha2 = 0.05 * noise_level
    res = np.zeros_like(image, dtype=np.float64)
    
    for x, y in Q:
        shifted_xy = shift(image, x, y)
        sgn = np.sign(shifted_xy - image)
        sgn_coef = shift(sgn, -x, -y)
        res += alpha1 * (sgn_coef - sgn) / np.sqrt(x**2 + y**2)

    for x, y in Q:
        shifted_xy = shift(image, x, y)
        shifted_minusxy = shift(image, -x, -y)
        sgn = np.sign(shifted_xy + shifted_minusxy - 2 * image)
        sgn_coef = shift(sgn, -x, -y)
        res += alpha2 * (sgn_coef - sgn) / np.sqrt(x**2 + y**2)
        
    return res

def gradient(image, kernel, blurry_image, Q, noise_level):
    residual = convolve2d(image, kernel, mode='same', boundary='symm') - blurry_image
    grad_data = convolve2d(residual, kernel[::-1, ::-1], mode='same', boundary='symm')
    grad_reg = tgv(image, Q, noise_level)
    return grad_data + grad_reg

def deconv(input_image, kernel, noise_level, max_iter=100):
    Q = [(1,0), (0,1), (1,1), (1,-1)]
    mu = 0.85
    lr_init = 1.0
    image = input_image.astype(np.float64)
    velocity = np.zeros_like(image)

    prev_residual = np.inf
    for i in range(max_iter):
        lr = lr_init * 0.5 * (1 + np.cos((i / max_iter) * np.pi))
        grad = gradient(image + mu * velocity, kernel, input_image, Q, noise_level)
        velocity = mu * velocity - lr * grad
        image += velocity

        np.clip(image, 0, 255, out=image)

        residual = np.sum(np.abs(convolve2d(image, kernel, mode='same', boundary='symm') - input_image))
        if i > 10 and residual > prev_residual:
            break
        prev_residual = residual

    return image


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input_image', type=str)
    parser.add_argument('kernel', type=str)
    parser.add_argument('output_image', type=str)
    parser.add_argument('noise_level', type=float)
    args = parser.parse_args()
    
    img = skio.imread(args.input_image)
    if img.ndim == 3:
        img = img[:, :, 0]

    ker = skio.imread(args.kernel)
    if ker.ndim == 3:
        ker = ker[:, :, 0]
    ker = ker.astype(np.float64)
    ker /= ker.sum()

    res = deconv(img, ker, args.noise_level)
    res = np.clip(res, 0, 255)
    res = np.round(res).astype(np.uint8)
    skio.imsave(args.output_image, res)
    '''
    orig_image = skio.imread("reference.bmp")
    if orig_image.ndim == 3:
        orig_image = orig_image[:, :, 0]
    print(psnr(img, orig_image))
    print(psnr(res, orig_image))
    '''  