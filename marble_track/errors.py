class MarbleTrackError(Exception):
    pass


class FootprintTooLargeError(MarbleTrackError):
    pass


class PathGenerationError(MarbleTrackError):
    pass


class SegmentTooLargeError(MarbleTrackError):
    pass
