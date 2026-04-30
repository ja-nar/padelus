def convert_pixel_distance_to_meters(pixel_distance, reference_length_in_meters, reference_length_in_pixels):    
    return (pixel_distance * reference_length_in_meters) / reference_length_in_pixels

def convert_meters_to_pixel_distance(meter_distance, reference_length_in_meters, reference_length_in_pixels):
    return (meter_distance * reference_length_in_pixels) / reference_length_in_meters