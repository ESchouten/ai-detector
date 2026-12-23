// The iPhone and iPad app: a window around the Compose UI (composeApp's iosMain).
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
    MainViewControllerKt.MainViewController()
  }

  func updateUIViewController(_ controller: UIViewController, context: Context) {}
}
