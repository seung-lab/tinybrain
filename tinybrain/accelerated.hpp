/*
Copyright (C) 2019,2025 William Silversmith

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/


#ifndef ACCELERATED_HPP
#define ACCELERATED_HPP

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>

#ifdef __x86_64
  #include "immintrin.h"
#endif

namespace accelerated {
                                                                                                                                                                                                                                                                                                                                    
template<typename> struct PromotedType;
template<> struct PromotedType<uint8_t> { using type = uint16_t; };
template<> struct PromotedType<uint16_t> { using type = uint32_t; };
template<> struct PromotedType<uint32_t> { using type = uint64_t; };
template<> struct PromotedType<uint64_t> { using type = uint64_t; };
template<> struct PromotedType<int8_t> { using type = int16_t; };
template<> struct PromotedType<int16_t> { using type = int32_t; };
template<> struct PromotedType<int32_t> { using type = int64_t; };
template<> struct PromotedType<int64_t> { using type = int64_t; };
template<> struct PromotedType<float> { using type = double; };
template<> struct PromotedType<double> { using type = double; };

// 2x2 below

template <typename T, typename U>
inline void accumulate_x_pass(
  T* channel, U* accum,
  const size_t sx, const size_t osx, 
  const size_t offset, const size_t o_offset
) {

  const bool odd_x = (sx & 0x01);

  size_t i_idx, o_idx;

  for (size_t x = 0, ox = 0; x < sx - (size_t)odd_x; x += 2, ox++) {
    i_idx = x + offset;
    o_idx = ox + o_offset;
    accum[o_idx] += channel[i_idx];
    accum[o_idx] += channel[i_idx + 1];
  }

  if (odd_x) {
    // << 1 bc we need to multiply by two on the edge 
    // to avoid darkening during render
    accum[(osx - 1) + o_offset] += static_cast<U>(channel[(sx - 1) + offset]) * 2;
  }
}

template <typename T>
void accumulate_2x2_dual_pass(
  T* channel, T* accum,
  const size_t sx, const size_t sy, 
  const size_t osx, const size_t osy,
  const size_t yoff, const size_t oyoff
) {
  const bool odd_x = (sx & 0x01);

  size_t x, ox;
  for (x = 0, ox = 0; x < sx - odd_x; x += 2, ox += 1) {
    accum[ox + oyoff] = (
        channel[x + yoff] + channel[x + 1 + yoff]
      + channel[x + sx + yoff] + channel[x + 1 + sx + yoff]
    );
  }

  if (odd_x) {
    // << 1 bc we need to multiply by two on the edge 
    // to avoid darkening during render
    accum[(osx - 1) + oyoff] += (channel[(sx - 1) + yoff]) * 2;
    accum[(osx - 1) + oyoff] += (channel[(sx - 1) + yoff + sx]) * 2;
  }
}

#ifdef __x86_64

template <>
inline void accumulate_2x2_dual_pass(
  float* channel, float* accum,
  const size_t sx, const size_t sy, 
  const size_t osx, const size_t osy,
  const size_t yoff, const size_t oyoff
) {

  const bool odd_x = (sx & 0x01);

  size_t x, ox;
  const size_t sxv = (sx >> 3) << 3; // minimum 8 elements

  __m128 row1, row2, res1, res2;
  for (x = 0, ox = 0; x < sxv; x += 8, ox += 4) {
    row1 = _mm_loadu_ps(channel + yoff + x);
    row2 = _mm_loadu_ps(channel + yoff + x + sx);
    res1 = _mm_add_ps(row1, row2);

    row1 = _mm_loadu_ps(channel + yoff + (x+4));
    row2 = _mm_loadu_ps(channel + yoff + (x+4) + sx);
    res2 = _mm_add_ps(row1, row2);

    _mm_storeu_ps(accum + oyoff + ox, _mm_hadd_ps(res1, res2));
  }

  size_t i_idx, o_idx;
  for (; x < sx - (size_t)odd_x; x += 2, ox++) {
    i_idx = x + yoff;
    o_idx = ox + oyoff;
    accum[o_idx] += channel[i_idx];
    accum[o_idx] += channel[i_idx + 1];
    accum[o_idx] += channel[i_idx + sx];
    accum[o_idx] += channel[i_idx + sx + 1];
  }

  if (odd_x) {
    // << 1 bc we need to multiply by two on the edge 
    // to avoid darkening during render
    accum[(osx - 1) + oyoff] += (channel[(sx - 1) + yoff]) * 2;
    accum[(osx - 1) + oyoff] += (channel[(sx - 1) + yoff + sx]) * 2;
  }
}

template <>
inline void accumulate_2x2_dual_pass(
  double* channel, double* accum,
  const size_t sx, const size_t sy, 
  const size_t osx, const size_t osy,
  const size_t yoff, const size_t oyoff
) {

  const bool odd_x = (sx & 0x01);

  size_t x, ox;
  const size_t sxv = (sx >> 2) << 2; // minimum 4 elements

  __m128d row1, row2, res1, res2;
  for (x = 0, ox = 0; x < sxv; x += 4, ox += 2) {
    row1 = _mm_loadu_pd(channel + yoff + x);
    row2 = _mm_loadu_pd(channel + yoff + x + sx);
    res1 = _mm_add_pd(row1, row2);

    row1 = _mm_loadu_pd(channel + yoff + (x+2));
    row2 = _mm_loadu_pd(channel + yoff + (x+2) + sx);
    res2 = _mm_add_pd(row1, row2);

    _mm_storeu_pd(accum + oyoff + ox, _mm_hadd_pd(res1, res2));
  }

  size_t i_idx, o_idx;
  for (; x < sx - (size_t)odd_x; x += 2, ox++) {
    i_idx = x + yoff;
    o_idx = ox + oyoff;
    accum[o_idx] += channel[i_idx];
    accum[o_idx] += channel[i_idx + 1];
    accum[o_idx] += channel[i_idx + sx];
    accum[o_idx] += channel[i_idx + sx + 1];
  }

  if (odd_x) {
    // << 1 bc we need to multiply by two on the edge 
    // to avoid darkening during render
    accum[(osx - 1) + oyoff] += (channel[(sx - 1) + yoff]) * 2;
    accum[(osx - 1) + oyoff] += (channel[(sx - 1) + yoff + sx]) * 2;
  }
}

#endif

template <typename T, typename U>
U* accumulate_2x2(
    T* channel, 
    const size_t sx, const size_t sy, 
    const size_t sz = 1, const size_t sw = 1, const size_t sv = 1
  ) {

  const size_t sxy = sx * sy;

  const size_t osx = (sx + 1) >> 1;
  const size_t osy = (sy + 1) >> 1;
  const size_t osxy = osx * osy;
  const size_t ovoxels = osxy * sz * sw * sv;

  const bool odd_y = (sy & 0x01);

  U* accum = new U[ovoxels]();

  size_t y, oy;
  size_t zoff, ozoff, oyoff;

  for (size_t v = 0; v < sv; v++) {
    for (size_t w = 0; w < sw; w++) {
      for (size_t z = 0; z < sz; z++) {
        zoff = sxy * (z + sz * (w + sw * v));
        ozoff = osxy * (z + sz * (w + sw * v));

        for (y = 0, oy = 0; y < sy - (size_t)odd_y; y++, oy++) {
          accumulate_x_pass<T, U>(
            channel, accum, 
            sx, osx,
            (sx * y + zoff), (osx * oy + ozoff)
          );

          y++;

          accumulate_x_pass<T, U>(
            channel, accum, 
            sx, osx,
            (sx * y + zoff), (osx * oy + ozoff)
          );
        }

        if (odd_y) {
          y = sy - 1;
          oy = osy - 1;
          oyoff = (osx * oy + ozoff);
          accumulate_x_pass<T, U>(
            channel, accum, 
            sx, osx,
            (sx * y + zoff), oyoff
          );
          
          // double values to prevent darkening 
          for (size_t x = 0; x < osx; x++) {
            accum[x + oyoff] *= 2;
          }
        }
      }
    }
  }

  return accum;
}

template <typename T>
T* accumulate_2x2f(
    T* channel, 
    const size_t sx, const size_t sy, 
    const size_t sz = 1, const size_t sw = 1, const size_t sv = 1
  ) {

  const size_t sxy = sx * sy;

  const size_t osx = (sx + 1) >> 1;
  const size_t osy = (sy + 1) >> 1;
  const size_t osxy = osx * osy;
  const size_t ovoxels = osxy * sz * sw * sv;

  const bool odd_y = (sy & 0x01);

  alignas(16) T* accum = new T[ovoxels]();

  size_t y, oy;
  size_t zoff, ozoff, oyoff;

  for (size_t v = 0; v < sv; v++) {
    for (size_t w = 0; w < sw; w++) {
      for (size_t z = 0; z < sz; z++) {
        zoff = sxy * (z + sz * (w + sw * v));
        ozoff = osxy * (z + sz * (w + sw * v));

        for (y = 0, oy = 0; y < sy - (size_t)odd_y; y += 2, oy++) {
          accumulate_2x2_dual_pass<T>(
            channel, accum, 
            sx, sy, 
            osx, osy,
            (sx * y + zoff), (osx * oy + ozoff)
          );
        }

        if (odd_y) {
          y = sy - 1;
          oy = osy - 1;
          oyoff = (osx * oy + ozoff);
          accumulate_x_pass<T, T>(
            channel, accum, 
            sx, osx,
            (sx * y + zoff), oyoff
          );
          
          // double values to prevent darkening 
          for (size_t x = 0; x < osx; x++) {
            accum[x + oyoff] *= 2;
          }
        }
      }
    }
  }

  return accum;
}

// lower memory version for a single mip level

template <typename T>
T* _average_pooling_2x2_single_mip(
  const T* channel, 
  const size_t sx, const size_t sy, 
  const size_t sz, const size_t sw = 1, const size_t sv = 1,
  T* out = NULL, const bool sparse = false
) {
  using T2 = typename PromotedType<T>::type; // e.g. uint8_t -> uint16_t

  const size_t sxy = sx * sy;

  const size_t osx = (sx + 1) >> 1;
  const size_t osy = (sy + 1) >> 1;
  const size_t osxy = osx * osy;
  const size_t ovoxels = osxy * sz * sw * sv;

  const size_t odd_x = static_cast<size_t>(sx & 0x01);
  const size_t odd_y = static_cast<size_t>(sy & 0x01);

  if (out == NULL) {
    out = new T[ovoxels]();
  }

  size_t x, ox, y, oy;
  size_t zoff, ozoff;

  for (size_t v = 0; v < sv; v++) {
    for (size_t w = 0; w < sw; w++) {
      for (size_t z = 0; z < sz; z++) {
        zoff = sxy * (z + sz * (w + sw * v));
        ozoff = osxy * (z + sz * (w + sw * v));

        if (sparse) {
          for (y = 0, oy = 0; y < sy - odd_y; y += 2, oy++) {
            for (x = 0, ox = 0; x < sx - odd_x; x += 2, ox++) {
              T a = channel[x + sx * y + zoff];
              T b = channel[(x+1) + sx * y + zoff];
              T c = channel[x + sx * (y+1) + zoff];
              T d = channel[(x+1) + sx * (y+1) + zoff];

              out[ox + osx * oy + ozoff] = static_cast<T>(
                (
                    static_cast<T2>(a) 
                  + static_cast<T2>(b)
                  + static_cast<T2>(c) 
                  + static_cast<T2>(d)
                ) / static_cast<T2>(
                    std::max(
                      static_cast<T>((a != 0) + (b != 0) + (c != 0) + (d != 0)),
                      static_cast<T>(1)
                    )
                  )
                );
            }

            if (odd_x) {
              T a = channel[x + sx * y + zoff];
              T b = channel[x + sx * (y+1) + zoff];
              out[(ox - 1) + osx * oy + ozoff] = static_cast<T>(
                (
                    static_cast<T2>(a)
                  + static_cast<T2>(b)
                ) / static_cast<T2>(
                  std::max(
                    static_cast<T>((a != 0) + (b != 0)),
                    static_cast<T>(1)
                )
              ));
            }
          }
        }
        else {
          for (y = 0, oy = 0; y < sy - odd_y; y += 2, oy++) {
            for (x = 0, ox = 0; x < sx - odd_x; x += 2, ox++) {
              out[ox + osx * oy + ozoff] = static_cast<T>(
                (
                    static_cast<T2>(channel[x + sx * y + zoff]) 
                  + static_cast<T2>(channel[(x+1) + sx * y + zoff])
                  + static_cast<T2>(channel[x + sx * (y+1) + zoff]) 
                  + static_cast<T2>(channel[(x+1) + sx * (y+1) + zoff])
                ) / 4
              );
            }

            if (odd_x) {
              out[(ox - 1) + osx * oy + ozoff] = static_cast<T>(
                (
                    static_cast<T2>(channel[x + sx * y + zoff])
                  + static_cast<T2>(channel[x + sx * (y+1) + zoff])
                ) / 2
              );
            }
          }        
        }

        if (odd_y) {
          y = sy - 1;
          oy = osy - 1;

          if (sparse) {
            for (x = 0, ox = 0; x < sx - odd_x; x += 2, ox++) {
              out[ox + osx * oy + ozoff] = static_cast<T>(
                (
                    static_cast<T2>(channel[x + sx * y + zoff]) 
                  + static_cast<T2>(channel[(x+1) + sx * y + zoff])
                ) / 2
              );
            }
          }
          else {
            T a = channel[x + sx * y + zoff];
            T b = channel[(x+1) + sx * y + zoff];
            for (x = 0, ox = 0; x < sx - odd_x; x += 2, ox++) {
              out[ox + osx * oy + ozoff] = static_cast<T>(
                (
                    static_cast<T2>(a) 
                  + static_cast<T2>(b)
                ) / static_cast<T2>(std::max(
                    static_cast<T>((a > 0) + (b > 0)),
                    static_cast<T>(1)
                ))
              );
            }          
          }

          if (odd_x) {
            out[(ox - 1) + osx * oy + ozoff] = channel[x + sx * y + zoff]; // corner
          }
        }
      }
    }
  }

  return out;
}

template <typename T>
T* _average_pooling_generic_single_mip(
  const T* channel, 
  const size_t sx, const size_t sy, const size_t sz, 
  const size_t stride_x, const size_t stride_y, const size_t stride_z,
  T* out = NULL, const bool sparse = false
) {

  const size_t sxy = sx * sy;

  const size_t osx = (sx + stride_x - 1) / stride_x;
  const size_t osy = (sy + stride_y - 1) / stride_y;
  const size_t osz = (sz + stride_z - 1) / stride_z;

  const size_t ovoxels = osx * osy * osz * osw * osv;

  const bool odd_x = (sx % stride_x) > 0;
  const bool odd_y = (sy % stride_y) > 0;
  const bool odd_z = (sz % stride_z) > 0;

  if (out == NULL) {
    out = new T[ovoxels]();
  }

  size_t grid_i = 0;


  for (size_t z = 0; z < sz; z += osz) {
    for (size_t y = 0; y < sy; y += osy) {
      for (size_t x = 0; x < sx; x += osx, grid_i++) {

        const size_t max_z = z + osz > sz ? (sz - z) : osz;
        const size_t max_y = y + osy > sy ? (sy - y) : osy;
        const size_t max_x = x + osx > sx ? (sx - x) : osx;

        uint64_t accum = 0;
        uint64_t nonzero = 0;
        for (size_t zi = 0; zi < max_z; zi++) {
          for (size_t yi = 0; yi < max_y; yi++) {
            for (size_t xi = 0; xi < max_x; xi++) {
              uint64_t loci = (x+xi) + sx * ((y+yi) + sy * (z+zi));
              accum += channel[loci];
              nonzero += (channel[loci] > 0);
            }
          }
        }

        if (sparse) {
          out[grid_i] = (nonzero > 0)
            ? (accum / nonzero)
            : 0;
        }
        else {
          out[grid_i] = accum / (max_z * max_y * max_x);
        }
      }
    }
  }

  return out;
}

// 2x2x2 below

template <typename T, typename U>
U* accumulate_2x2x2(
    T* channel, 
    const size_t sx, const size_t sy, 
    const size_t sz, const size_t sw = 1, const size_t sv = 1
  ) {

  const size_t sxy = sx * sy;

  const size_t osx = (sx + 1) >> 1;
  const size_t osy = (sy + 1) >> 1;
  const size_t osz = (sz + 1) >> 1;
  const size_t osxy = osx * osy;
  const size_t ovoxels = osxy * osz * sw * sv;

  const bool odd_y = (sy & 0x01);
  const bool odd_z = (sz & 0x01);

  U* accum = new U[ovoxels]();

  size_t y, oy;
  size_t z, oz;
  size_t zoff, ozoff, oyoff;

  for (size_t v = 0; v < sv; v++) {
    for (size_t w = 0; w < sw; w++) {
      for (z = 0, oz = 0; z < sz - (size_t)odd_z; oz++) {
        ozoff = osxy * (oz + osz * (w + sw * v));
        
        for (size_t zz = 0; zz < 2 && z < sz - (size_t)odd_z; zz++, z++) {
          zoff = sxy * (z + sz * (w + sw * v));

          for (y = 0, oy = 0; y < sy - (size_t)odd_y; y++, oy++) {
            accumulate_x_pass<T, U>(
              channel, accum, 
              sx, osx,
              (sx * y + zoff), (osx * oy + ozoff)
            );

            y++;

            accumulate_x_pass<T, U>(
              channel, accum, 
              sx, osx,
              (sx * y + zoff), (osx * oy + ozoff)
            );
          }

          if (odd_y) {
            y = sy - 1;
            oy = osy - 1;
            oyoff = (osx * oy + ozoff);
            accumulate_x_pass<T, U>(
              channel, accum, 
              sx, osx,
              (sx * y + zoff), oyoff
            );
          }
        }

        if (odd_y) {
          y = sy - 1;
          oy = osy - 1;
          oyoff = (osx * oy + ozoff);
          // double values to prevent darkening 
          for (size_t x = 0; x < osx; x++) {
            accum[x + oyoff] *= 2;
          }
        }
      }

      if (odd_z) {
        z = sz - 1;
        oz = osz - 1;
        ozoff = osxy * (oz + osz * (w + sw * v));
        zoff = sxy * (z + sz * (w + sw * v));

        for (y = 0, oy = 0; y < sy - (size_t)odd_y; y++, oy++) {
          accumulate_x_pass<T, U>(
            channel, accum, 
            sx, osx,
            (sx * y + zoff), (osx * oy + ozoff)
          );

          y++;

          accumulate_x_pass<T, U>(
            channel, accum, 
            sx, osx,
            (sx * y + zoff), (osx * oy + ozoff)
          );
        }

        if (odd_y) {
          y = sy - 1;
          oy = osy - 1;
          oyoff = (osx * oy + ozoff);
          accumulate_x_pass<T, U>(
            channel, accum, 
            sx, osx,
            (sx * y + zoff), oyoff
          );
          
          // double values to prevent darkening 
          for (size_t x = 0; x < osx; x++) {
            accum[x + oyoff] *= 2;
          }
        }

        // double values to prevent darkening 
        for (size_t i = 0; i < osxy; i++) {
          accum[i + ozoff] *= 2;
        }
      }
    }
  }

  return accum;
}

template <typename T>
T* _average_pooling_2x2x2_single_mip(
  const T* channel, 
  const size_t sx, const size_t sy, 
  const size_t sz, const size_t sw = 1, const size_t sv = 1,
  T* out = NULL
) {
  using T2 = typename PromotedType<T>::type; // e.g. uint8_t -> uint16_t

  const size_t sxy = sx * sy;

  const size_t osx = (sx + 1) >> 1;
  const size_t osy = (sy + 1) >> 1;
  const size_t osz = (sz + 1) >> 1;
  const size_t osxy = osx * osy;
  const size_t ovoxels = osxy * sz * sw * sv;

  const size_t odd_x = static_cast<size_t>(sx & 0x01);
  const size_t odd_y = static_cast<size_t>(sy & 0x01);
  const size_t odd_z = static_cast<size_t>(sz & 0x01);

  if (out == NULL) {
    out = new T[ovoxels]();
  }

  size_t x, ox, y, oy, z, oz;
  size_t zoff, ozoff;

  for (size_t v = 0; v < sv; v++) {
    for (size_t w = 0; w < sw; w++) {
      for (z = 0, oz = 0; z < sz - odd_z; z += 2, oz++) {
        zoff = sxy * (z + sz * (w + sw * v));
        ozoff = osxy * (oz + osz * (w + sw * v));

        for (y = 0, oy = 0; y < sy - odd_y; y += 2, oy++) {
          for (x = 0, ox = 0; x < sx - odd_x; x += 2, ox++) {
            out[ox + osx * oy + ozoff] = static_cast<T>(
              (
                  static_cast<T2>(channel[x + sx * y + zoff]) 
                + static_cast<T2>(channel[(x+1) + sx * y + zoff])
                + static_cast<T2>(channel[x + sx * (y+1) + zoff]) 
                + static_cast<T2>(channel[(x+1) + sx * (y+1) + zoff])
                + static_cast<T2>(channel[x + sx * y + zoff + sxy]) 
                + static_cast<T2>(channel[(x+1) + sx * y + zoff + sxy])
                + static_cast<T2>(channel[x + sx * (y+1) + zoff + sxy]) 
                + static_cast<T2>(channel[(x+1) + sx * (y+1) + zoff + sxy])
              ) / 8
            );
          }

          if (odd_x) {
            x = sx - 1;
            ox = osx - 1;
            out[ox + osx * oy + ozoff] = static_cast<T>(
              (
                  static_cast<T2>(channel[x + sx * y + zoff])
                + static_cast<T2>(channel[x + sx * (y+1) + zoff])
                + static_cast<T2>(channel[x + sx * y + zoff + sxy])
                + static_cast<T2>(channel[x + sx * (y+1) + zoff + sxy])
              ) / 4
            );
          }
        }

        if (odd_y) {
          y = sy - 1;
          oy = osy - 1;

          for (x = 0, ox = 0; x < sx - odd_x; x += 2, ox++) {
            out[ox + osx * oy + ozoff] = static_cast<T>(
              (
                  static_cast<T2>(channel[x + sx * y + zoff]) 
                + static_cast<T2>(channel[(x+1) + sx * y + zoff])
                + static_cast<T2>(channel[x + sx * y + zoff + sxy]) 
                + static_cast<T2>(channel[(x+1) + sx * y + zoff + sxy])
              ) / 4
            );
          }

          if (odd_x) {
            out[(osx - 1) + osx * oy + ozoff] = (
                channel[(sx-1) + sx * (sy-1) + zoff]
              + channel[(sx-1) + sx * (sy-1) + zoff + sxy] // corner
            ) / 2;
          }
        }
      }

      if (odd_z) {
        z = sz - 1;
        zoff = sxy * (z + sz * (w + sw * v));
        ozoff = osxy * ((osz - 1) + osz * (w + sw * v));

        for (y = 0, oy = 0; y < sy - odd_y; y += 2, oy++) {
          for (x = 0, ox = 0; x < sx - odd_x; x += 2, ox++) {
            out[ox + osx * oy + ozoff] = static_cast<T>(
              (
                  static_cast<T2>(channel[x + sx * y + zoff]) 
                + static_cast<T2>(channel[(x+1) + sx * y + zoff])
                + static_cast<T2>(channel[x + sx * (y+1) + zoff]) 
                + static_cast<T2>(channel[(x+1) + sx * (y+1) + zoff])
              ) / 4
            );
          }

          if (odd_x) {
            out[(osx - 1) + osx * oy + ozoff] = static_cast<T>(
              (
                  static_cast<T2>(channel[(sx - 1) + sx * y + zoff])
                + static_cast<T2>(channel[(sx - 1) + sx * (y+1) + zoff])
              ) / 2
            );
          }
        }

        if (odd_y) {
          y = sy - 1;
          oy = osy - 1;

          for (x = 0, ox = 0; x < sx - odd_x; x += 2, ox++) {
            out[ox + osx * oy + ozoff] = static_cast<T>(
              (
                  static_cast<T2>(channel[x + sx * y + zoff]) 
                + static_cast<T2>(channel[(x+1) + sx * y + zoff])
              ) / 2
            );
          }

          if (odd_x) {
            out[(osx-1) + osx * oy + ozoff] = channel[(sx-1) + sx * (sy-1) + zoff]; // corner
          }
        }
      }
    }
  }

  return out;
}

template <typename T, typename U>
inline void denominator_x_pass(
  T* channel, U* denom,
  const size_t sx, const size_t osx, 
  const size_t offset, const size_t o_offset
) {

  const bool odd_x = (sx & 0x01);

  size_t i_idx, o_idx;

  for (size_t x = 0, ox = 0; x < sx - (size_t)odd_x; x += 2, ox++) {
    i_idx = x + offset;
    o_idx = ox + o_offset;
    denom[o_idx] += static_cast<U>(channel[i_idx] != 0);
    denom[o_idx] += static_cast<U>(channel[i_idx + 1] != 0);
  }

  if (odd_x) {
    // << 1 bc we need to multiply by two on the edge 
    // to avoid darkening during render
    denom[(osx - 1) + o_offset] += static_cast<U>(channel[(sx - 1) + offset] != 0);
  }
}

// used for sparse=True only
template <typename T, typename U>
U* denominator_2x2(
    T* channel, 
    const size_t sx, const size_t sy, 
    const size_t sz, 
    const size_t sw = 1, const size_t sv = 1
  ) {

  const size_t sxy = sx * sy;

  const size_t osx = (sx + 1) >> 1;
  const size_t osy = (sy + 1) >> 1;
  const size_t osz = sz;
  const size_t osxy = osx * osy;
  const size_t ovoxels = osxy * osz * sw * sv;

  const bool odd_y = (sy & 0x01);

  U* denom = new U[ovoxels]();

  size_t y, oy;
  size_t zoff, ozoff, oyoff;

  for (size_t v = 0; v < sv; v++) {
    for (size_t w = 0; w < sw; w++) {
      for (size_t z = 0; z < sz; z++) {
        zoff = sxy * (z + sz * (w + sw * v));
        ozoff = osxy * (z + sz * (w + sw * v));
        
        for (y = 0, oy = 0; y < sy - (size_t)odd_y; y++, oy++) {
          denominator_x_pass<T, U>(
            channel, denom, 
            sx, osx,
            (sx * y + zoff), (osx * oy + ozoff)
          );

          y++;

          denominator_x_pass<T, U>(
            channel, denom, 
            sx, osx,
            (sx * y + zoff), (osx * oy + ozoff)
          );
        }

        if (odd_y) {
          y = sy - 1;
          oy = osy - 1;
          oyoff = (osx * oy + ozoff);
          denominator_x_pass<T, U>(
            channel, denom, 
            sx, osx,
            (sx * y + zoff), oyoff
          );
        }
      }

      if (odd_y) {
        y = sy - 1;
        oy = osy - 1;
        oyoff = (osx * oy + ozoff);
        // double values to prevent darkening 
        for (size_t x = 0; x < osx; x++) {
          denom[x + oyoff] *= 2;
        }
      }
    }
  }

  return denom;
}

// used for sparse=True only
template <typename T, typename U>
U* denominator_2x2x2(
    T* channel, 
    const size_t sx, const size_t sy, 
    const size_t sz,
    const size_t sw = 1, const size_t sv = 1
  ) {

  const size_t sxy = sx * sy;

  const size_t osx = (sx + 1) >> 1;
  const size_t osy = (sy + 1) >> 1;
  const size_t osz = (sz + 1) >> 1;
  const size_t osxy = osx * osy;
  const size_t ovoxels = osxy * osz * sw * sv;

  const bool odd_y = (sy & 0x01);
  const bool odd_z = (sz & 0x01);

  U* denom = new U[ovoxels]();

  size_t y, oy;
  size_t z, oz;
  size_t zoff, ozoff, oyoff;

  for (size_t v = 0; v < sv; v++) {
    for (size_t w = 0; w < sw; w++) {
      for (z = 0, oz = 0; z < sz - (size_t)odd_z; oz++) {
        ozoff = osxy * (oz + osz * (w + sw * v));
        
        for (size_t zz = 0; zz < 2 && z < sz - (size_t)odd_z; zz++, z++) {
          zoff = sxy * (z + sz * (w + sw * v));

          for (y = 0, oy = 0; y < sy - (size_t)odd_y; y++, oy++) {
            denominator_x_pass<T, U>(
              channel, denom, 
              sx, osx,
              (sx * y + zoff), (osx * oy + ozoff)
            );

            y++;

            denominator_x_pass<T, U>(
              channel, denom, 
              sx, osx,
              (sx * y + zoff), (osx * oy + ozoff)
            );
          }

          if (odd_y) {
            y = sy - 1;
            oy = osy - 1;
            oyoff = (osx * oy + ozoff);
            denominator_x_pass<T, U>(
              channel, denom, 
              sx, osx,
              (sx * y + zoff), oyoff
            );
          }
        }

        if (odd_y) {
          y = sy - 1;
          oy = osy - 1;
          oyoff = (osx * oy + ozoff);
          // double values to prevent darkening 
          for (size_t x = 0; x < osx; x++) {
            denom[x + oyoff] *= 2;
          }
        }
      }

      if (odd_z) {
        z = sz - 1;
        oz = osz - 1;
        ozoff = osxy * (oz + osz * (w + sw * v));
        zoff = sxy * (z + sz * (w + sw * v));

        for (y = 0, oy = 0; y < sy - (size_t)odd_y; y++, oy++) {
          denominator_x_pass<T, U>(
            channel, denom, 
            sx, osx,
            (sx * y + zoff), (osx * oy + ozoff)
          );

          y++;

          denominator_x_pass<T, U>(
            channel, denom, 
            sx, osx,
            (sx * y + zoff), (osx * oy + ozoff)
          );
        }

        if (odd_y) {
          y = sy - 1;
          oy = osy - 1;
          oyoff = (osx * oy + ozoff);
          denominator_x_pass<T, U>(
            channel, denom, 
            sx, osx,
            (sx * y + zoff), oyoff
          );

          // double values to prevent darkening 
          for (size_t x = 0; x < osx; x++) {
            denom[x + oyoff] *= 2;
          }
        }

        // double values to prevent darkening 
        for (size_t i = 0; i < osxy; i++) {
          denom[i + ozoff] *= 2;
        }
      }
    }
  }

  return denom;
}


template <typename T, typename U>
inline void render_image(T* accum, U* oimg, const uint32_t bitshift, const size_t ovoxels) {
  if constexpr (std::is_signed<T>::value) {
    for (size_t i = 0; i < ovoxels; i++) {
      oimg[i] = (accum[i] < 0) 
        ? -static_cast<U>(std::abs(accum[i]) >> bitshift)
        : static_cast<U>(accum[i] >> bitshift);
    }
  } 
  else {
    for (size_t i = 0; i < ovoxels; i++) {
      oimg[i] = static_cast<U>(accum[i] >> bitshift);
    }
  }
}

template <typename T, typename U>
inline void render_image_sparse(T* numerator, T* denominator, U* oimg, const size_t ovoxels) {
  for (size_t i = 0; i < ovoxels; i++) {
    if (denominator[i] == 0) {
      oimg[i] = 0;
    }
    else {
      oimg[i] = static_cast<U>(numerator[i] / denominator[i]);
    }
  }
}

template <typename T>
inline void render_image_floating(T* accum, T* oimg, const T divisor, const size_t ovoxels) {
  for (size_t i = 0; i < ovoxels; i++) {
    oimg[i] = accum[i] / divisor;
  }
}

template <typename T>
inline void render_image_floating_sparse(T* accum, T* denominator, T* oimg, const size_t ovoxels) {
  for (size_t i = 0; i < ovoxels; i++) {
    if (denominator[i] == 0) {
      oimg[i] = 0;
    }
    else {
      oimg[i] = accum[i] / denominator[i];
    }
  }
}

template <typename T>
inline void shift_right(T* accum, const size_t ovoxels, const size_t bits) {
  for (size_t i = 0; i < ovoxels; i++) {
    accum[i] >>= bits;
  }
}

template <typename T>
inline void _mode_pooling_2x2(
  T* img, T* oimg,
  const size_t sx, const size_t sy, 
  const size_t sz, const size_t sw,
  const size_t sv,
  const size_t stride_x, const size_t stride_y,
  const size_t stride_z, const size_t stride_w,
  const size_t stride_v
) {
  const size_t osx = (sx + 1) >> 1;
  const size_t osy = (sy + 1) >> 1;
  
  size_t x, y, z, w, v;
  T a, b, c, d;

  size_t ox, oy, out;

  const size_t xodd = (sx & 0x01);
  const size_t yodd = (sy & 0x01);

  auto idx = [&](size_t x, size_t y, size_t z, size_t w, size_t v) {
    return x * stride_x + y * stride_y + z * stride_z + w * stride_w + v * stride_v;
  };

  auto oidx = [&](size_t x, size_t y, size_t z, size_t w, size_t v) {
    return x + osx * (y + osy * (z + sz * (w + sw * v)));
  };

  for (v = 0; v < sv; v++) {
    for (w = 0; w < sw; w++) {
      for (z = 0; z < sz; z++) {
        oy = 0;

        for (y = 0; y < sy - yodd; y += 2) {
          ox = 0;

          for (x = 0; x < sx - xodd; x += 2) {
            a = img[idx(x,y,z,w,v)];
            b = img[idx(x+1,y,z,w,v)];
            c = img[idx(x,y+1,z,w,v)];
            d = img[idx(x+1,y+1,z,w,v)];

            out = oidx(ox, oy, z, w, v);

            if (a == b) {
              oimg[out] = a;
            }
            else if (a == c) {
              oimg[out] = a;
            }
            else if (b == c) {
              oimg[out] = b;
            }
            else {
              oimg[out] = d;
            }

            ox++;
          }
          if (xodd) {
            out = oidx(osx - 1, oy, z, w, v);
            oimg[out] = img[idx(sx - 1, y, z, w, v)];
          }
          oy++;
        }
        if (yodd) {
          for (x = 0; x < osx - xodd; x++) {
            oimg[oidx(x, osy - 1, z, w, v)] = img[idx(2*x, sy - 1, z, w, v)];
          }
          if (xodd) {
            oimg[oidx(osx - 1, osy - 1, z, w, v)] = img[idx(sx - 1, sy - 1, z, w, v)];
          }
        }
      }
    }
  }
}

// MODE POOLING 2x2x2
// based on code by Chris Jordan, 2017

template <typename T>
inline void _mode_pooling_2x2x2(
  T* img, T* oimg,
  const size_t sx, const size_t sy, 
  const size_t sz, const size_t sw = 1, const size_t sv = 1,
  const bool sparse = false
) {

  const size_t sxy = sx * sy;

  const size_t osx = (sx + 1) >> 1;
  const size_t osy = (sy + 1) >> 1;

  T vals[8];
  T cur_val, max_val;
  size_t max_ct, cur_ct;

  for (size_t v = 0; v < sv; v++) {
    for (size_t w = 0; w < sw; w++) {
      for (size_t z = 0; z < sz; z += 2) {
        for (size_t y = 0; y < sy; y += 2) {
          for (size_t x = 0; x < sx; x += 2) {
            size_t offset = x + sx * (y + sy * (z + sz * (w + sw * v)));
            
            size_t plus_x = (x < sx - 1);
            size_t plus_y = (y < sy - 1) * sx;
            size_t plus_z = (z < sz - 1) * sxy;

            vals[0] = img[ offset ];
            vals[1] = img[ offset + plus_x ];
            vals[2] = img[ offset + plus_y ];
            vals[3] = img[ offset + plus_x + plus_y ];
            vals[4] = img[ offset + plus_z ];
            vals[5] = img[ offset + plus_x + plus_z ];
            vals[6] = img[ offset + plus_y + plus_z ];
            vals[7] = img[ offset + plus_x + plus_y + plus_z ];
            
            size_t o_loc = (x >> 1) + osx * ((y >> 1) + osy * ((z >> 1) + sz * (w + sw * v)));
            // These two if statements could be removed, but they add a very small
            // cost on random data (< 10%) and can speed up connectomics data by ~4x
            if (vals[0] == vals[1] && vals[0] == vals[2] && vals[0] == vals[3] && (!sparse || vals[0] != 0)) {
              oimg[o_loc] = vals[0];
              continue;
            }
            else if (vals[4] == vals[5] && vals[4] == vals[6] && vals[4] == vals[7] && (!sparse || vals[4] != 0)) {
              oimg[o_loc] = vals[4];
              continue;
            }

            if (sparse && vals[0] == 0) {
              max_ct = 0;
              max_val = 0;
            }
            else {
              max_ct = 1;
              max_val = vals[0];
            }

            // no need to evaluate t=0, as if max_ct
            // is 1 at the last entry, it can't go higher than
            // 1, so we'll just take the last entry as good
            for (short int t = 7; t >= 1; t--) {
              cur_val = vals[t];
              if (sparse && cur_val == 0) {
                continue;
              }

              cur_ct = 1;
              for (short int p = t-1; p >= 0; p--) {
                cur_ct += (cur_val == vals[p]);
              }

              if (cur_ct >= 4) {
                max_val = cur_val;
                break;
              }
              else if (cur_ct > max_ct) {
                max_ct = cur_ct;
                max_val = cur_val;
              }
            }

            oimg[o_loc] = max_val;
          }
        }
      }
    }
  }
}


};

#endif
