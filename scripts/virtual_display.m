// Virtual 1920x1080@60 second display for on-screen tests without a projector
// (macOS private CGVirtualDisplay API, as DeskPad / Chromium use). Extends the desktop
// to the right of the built-in screen; the display lives as long as the process.
//   clang -fobjc-arc -framework Foundation -framework CoreGraphics scripts/virtual_display.m -o $B/vdisp && $B/vdisp &
//   WZRD_OUTPUT=display:1 pnpm tauri dev      # the output goes fullscreen on it, like the gig projector
// Kill the process to unplug it. The app then remembers it as the last output display
// (~/Library/Application Support/build.gigabrain.wzrd/settings.json output.display): restore that.
#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
@interface CGVirtualDisplayDescriptor : NSObject
@property(retain, nonatomic) dispatch_queue_t queue;
@property(retain, nonatomic) NSString *name;
@property(nonatomic) unsigned int maxPixelsHigh;
@property(nonatomic) unsigned int maxPixelsWide;
@property(nonatomic) CGSize sizeInMillimeters;
@property(nonatomic) unsigned int serialNum;
@property(nonatomic) unsigned int productID;
@property(nonatomic) unsigned int vendorID;
@property(copy, nonatomic) void (^terminationHandler)(id, id);
@end
@interface CGVirtualDisplayMode : NSObject
- (id)initWithWidth:(unsigned int)w height:(unsigned int)h refreshRate:(double)r;
@end
@interface CGVirtualDisplaySettings : NSObject
@property(retain, nonatomic) NSArray *modes;
@property(nonatomic) unsigned int hiDPI;
@end
@interface CGVirtualDisplay : NSObject
- (id)initWithDescriptor:(CGVirtualDisplayDescriptor *)d;
- (BOOL)applySettings:(CGVirtualDisplaySettings *)s;
@property(readonly, nonatomic) unsigned int displayID;
@end
int main(int argc, const char **argv) {
  @autoreleasepool {
    CGVirtualDisplayDescriptor *d = [CGVirtualDisplayDescriptor new];
    d.queue = dispatch_get_main_queue();
    d.name = @"WZRD Virtual Projector";
    d.maxPixelsWide = 1920; d.maxPixelsHigh = 1080;
    d.sizeInMillimeters = CGSizeMake(1600, 900);
    d.serialNum = 0x5A52; d.productID = 0x1234; d.vendorID = 0x3456;
    d.terminationHandler = ^(id a, id b) { NSLog(@"virtual display terminated"); };
    CGVirtualDisplay *v = [[CGVirtualDisplay alloc] initWithDescriptor:d];
    if (!v) { fprintf(stderr, "create failed\n"); return 1; }
    CGVirtualDisplaySettings *s = [CGVirtualDisplaySettings new];
    s.hiDPI = 0;
    s.modes = @[[[CGVirtualDisplayMode alloc] initWithWidth:1920 height:1080 refreshRate:60]];
    if (![v applySettings:s]) { fprintf(stderr, "applySettings failed\n"); return 1; }
    printf("virtual display id %u\n", v.displayID); fflush(stdout);
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 2*NSEC_PER_SEC), dispatch_get_main_queue(), ^{
      CGDirectDisplayID builtin = 0; uint32_t n = 0; CGDirectDisplayID ids[8];
      CGGetOnlineDisplayList(8, ids, &n);
      for (uint32_t i = 0; i < n; i++) if (CGDisplayIsBuiltin(ids[i])) builtin = ids[i];
      CGDisplayConfigRef c; CGBeginDisplayConfiguration(&c);
      CGConfigureDisplayMirrorOfDisplay(c, v.displayID, kCGNullDirectDisplay);
      if (builtin) {
        CGConfigureDisplayMirrorOfDisplay(c, builtin, kCGNullDirectDisplay);
        CGConfigureDisplayOrigin(c, builtin, 0, 0);
        CGConfigureDisplayOrigin(c, v.displayID, (int32_t)CGDisplayPixelsWide(builtin), 0);
      }
      CGError e = CGCompleteDisplayConfiguration(c, kCGConfigureForSession);
      printf("configured err=%d builtin=%u main=%u\n", e, builtin, CGMainDisplayID()); fflush(stdout);
    });
    dispatch_main();
  }
}
