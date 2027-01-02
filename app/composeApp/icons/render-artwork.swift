// Run with `swift app/composeApp/icons/render-artwork.swift` after editing the SVGs, then
// `python app/composeApp/icons/render-ico.py` for Windows.
import AppKit

let assets = URL(fileURLWithPath: #filePath).deletingLastPathComponent()

func render(_ source: String, to output: URL, width: Int, height: Int) throws {
    let image = NSImage(contentsOf: assets.appendingPathComponent(source))!
    let bitmap = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true,
        isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0
    )!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
    image.draw(in: NSRect(x: 0, y: 0, width: width, height: height))
    NSGraphicsContext.restoreGraphicsState()
    try bitmap.representation(using: .png, properties: [:])!.write(to: output)
}

// The background of the Mac disk image.
let dmg = "../../../distribution/macos/"
for scale in [1, 2] {
    let name = scale == 1 ? "background.png" : "background@2x.png"
    try render(dmg + "background.svg", to: assets.appendingPathComponent(dmg + name),
               width: 660 * scale, height: 420 * scale)
}

// What a phone's home screen and an installed web app show: served with the app for browsers,
// and the icons of the Android and iPhone apps.
let web = "../src/wasmJsMain/resources/"
for (source, output, size) in [
    ("favicon.svg", "app.png", 512),
    ("favicon.svg", "../src/commonMain/composeResources/drawable/mark.png", 96),
    ("favicon.svg", web + "icon-192.png", 192),
    ("favicon.svg", web + "icon-512.png", 512),
    ("home-screen-icon.svg", web + "icon-maskable-512.png", 512),
    ("home-screen-icon.svg", web + "apple-touch-icon.png", 180),
    ("home-screen-icon.svg", "../../androidApp/src/main/res/drawable-nodpi/icon_maskable.png", 512),
    ("home-screen-icon.svg", "../../iosApp/App/Assets.xcassets/AppIcon.appiconset/icon-1024.png", 1024),
] {
    try render(source, to: assets.appendingPathComponent(output), width: size, height: size)
}

let scratch = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
let iconset = scratch.appendingPathComponent("AI Detector.iconset")
try FileManager.default.createDirectory(at: iconset, withIntermediateDirectories: true)
defer { try? FileManager.default.removeItem(at: scratch) }

for size in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let suffix = scale == 1 ? "" : "@2x"
        let output = iconset.appendingPathComponent("icon_\(size)x\(size)\(suffix).png")
        try render("app-icon.svg", to: output, width: size * scale, height: size * scale)
    }
}

let iconutil = Process()
iconutil.executableURL = URL(fileURLWithPath: "/usr/bin/iconutil")
iconutil.arguments = ["-c", "icns", iconset.path, "-o", assets.appendingPathComponent("AI Detector.icns").path]
try iconutil.run()
iconutil.waitUntilExit()
exit(iconutil.terminationStatus)
