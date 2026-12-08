use super::*;

impl VulkanContext {
    pub fn supports_depth_format(&self, format: Format, samples: SampleCount) -> bool {
        if !format.is_depth() {
            return false;
        }
        let usage = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        unsafe {
            self.instance.get_physical_device_image_format_properties(
                self.pdevice,
                lib_to_vk_image_format(&format),
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                usage,
                vk::ImageCreateFlags::empty(),
            )
        }
        .map(|properties| properties.sample_counts.contains(samples.into()))
        .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn float_depth_format_has_depth_only_aspect_and_four_bytes() {
        assert!(Format::D32F.is_depth());
        assert_eq!(Format::D32F.aspect(), AspectMask::Depth);
        assert_eq!(
            lib_to_vk_image_format(&Format::D32F),
            vk::Format::D32_SFLOAT
        );
        assert_eq!(
            super::super::conversions::vk_to_lib_image_format(vk::Format::D32_SFLOAT).unwrap(),
            Format::D32F
        );
        assert_eq!(
            channel_count(&Format::D32F) * bytes_per_channel(&Format::D32F),
            4
        );
    }
}
