Feature gallery
===============

What does each radiomics feature class actually look at? The pictures below are
computed on a synthetic ROI with a bin width of 25, in 2D and with
8-connectivity, purely as an **explanation**. fastrad computes the full 3D
PyRadiomics / IBSI definitions; these figures are produced by
``docs/make_gallery.py`` (pass your own image and mask to see your data).

.. image:: img/gallery/gallery_all.png
   :alt: One panel per feature class
   :width: 100%

Every feature starts from an **image** and a **mask** that marks the region of
interest (ROI). Intensities inside the ROI are discretised into gray levels
(``bin_width``); the classes differ in *what they count*.

Shape
-----

.. image:: img/gallery/shape.png
   :width: 360px
   :align: right

Geometry of the mask only, no intensities: volume, surface area, sphericity,
maximum diameters, axis lengths. Useful for describing how compact or irregular a
lesion is.

First order
-----------

.. image:: img/gallery/firstorder.png
   :width: 360px
   :align: right

Statistics of the intensity histogram, ignoring where voxels are: mean, median,
entropy, skewness, kurtosis, energy. Fast, and a good first look at an ROI.

GLCM (gray level co-occurrence matrix)
--------------------------------------

.. image:: img/gallery/glcm.png
   :width: 360px
   :align: right

How often a voxel with gray level *i* sits next to one with level *j*. A bright
diagonal means smooth texture; mass away from the diagonal means abrupt changes
(contrast).

GLRLM (gray level run length matrix)
------------------------------------

.. image:: img/gallery/glrlm.png
   :width: 360px
   :align: right

Lengths of straight runs of identical gray level. Coarse textures have long runs,
fine textures short ones.

GLSZM (gray level size zone matrix)
-----------------------------------

.. image:: img/gallery/glszm.png
   :width: 360px
   :align: right

Sizes of connected zones of identical gray level, in any direction. Large zones
indicate homogeneous regions; many small zones indicate heterogeneity.

GLDM (gray level dependence matrix)
-----------------------------------

.. image:: img/gallery/gldm.png
   :width: 360px
   :align: right

For each voxel, how many neighbours share (or nearly share) its gray level. It
measures how locally dependent the texture is.

NGTDM (neighbourhood gray tone difference matrix)
-------------------------------------------------

.. image:: img/gallery/ngtdm.png
   :width: 360px
   :align: right

For each gray level, the summed difference between a voxel and the average of its
neighbours. It feeds features such as coarseness, contrast, busyness, complexity
and strength.

Where the time goes
-------------------

Median time per class for one real lung tumour (56,637 voxels), measured on an
RTX 4070 and an i9-14900KF with a single CPU thread. Each class is timed in its own
call including its own gray-level binning, so rows do not sum exactly to the full
extraction.

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Class
     - fastrad CPU (ms)
     - fastrad GPU (ms)
     - CPU / GPU
   * - shape
     - 24.0
     - 6.6
     - 3.6x
   * - firstorder
     - 7.4
     - 1.0
     - 7.7x
   * - glcm
     - 33.9
     - 6.2
     - 5.5x
   * - glrlm
     - 59.3
     - 1.7
     - 35.7x
   * - glszm
     - 64.5
     - 6.5
     - 10.0x
   * - gldm
     - 9.7
     - 1.3
     - 7.4x
   * - ngtdm
     - 15.4
     - 1.9
     - 8.3x
   * - **full extraction**
     - **211.5**
     - **30.1**
     - **7.0x**

Texture classes (GLRLM, GLSZM, GLCM) dominate CPU time, which is why they gain the
most from the GPU. See the :doc:`interactive explorer <explorer>` for scaling with
ROI size.
