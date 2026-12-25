// The app for iPhone and iPad: a window around the app of composeApp.
import AiDetector
import SwiftUI

@main
struct AIDetectorApp: App {
  var body: some Scene {
    WindowGroup { ComposeView().ignoresSafeArea() }
  }
}

struct ComposeView: UIViewControllerRepresentable {
  func makeUIViewController(context: Context) -> UIViewController {
    ApplePhoneKt.mainViewController()
  }

  func updateUIViewController(_ controller: UIViewController, context: Context) {}
}
