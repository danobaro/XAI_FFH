to run the app use
.\venv\Scripts\activate
python app.py


how to package flask for redistribution

1. install pyinstaller and webview
	pip install pywebview pyinstaller

2. add this to use code to create a window frame
	window = webview.create_window("Depression Detection", app, width=800, height=600)

3. instead of usíng app.run(debug=True) start the code use
   	webview.start()

you have successfully build you code, the next step is to create an executable file that can be shared.
use the command below

	pyinstaller app.py --onefile --noconsole --add-data "templates;templates" --add-data "static;static" --add-data "tailwind.config.js;."

explanation of the code anove
1. --add-data "templates;templates": Includes the templates directory in the executable.

2. --add-data "static;static": Includes the static directory (e.g., CSS, JS, images).

3. --add-data "tailwind.config.js;.": Includes the tailwind.config.js file in the root directory of the executable. 