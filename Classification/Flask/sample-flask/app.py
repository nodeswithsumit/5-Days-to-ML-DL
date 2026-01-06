from flask import Flask, render_template, redirect, url_for, request

app = Flask(__name__)

@app.route('/hello/<name>')
def hello(name):
    # render_template looks in the /templates folder automatically
    # we pass 'name' from the URL into the 'user_name' variable in HTML
    return render_template('greeting.html', user_name=name)

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/hello')
def hello_default():
    # Redirect to the named hello route with a default name to avoid 404
    return redirect(url_for('hello', name='Guest'))


@app.route('/greet', methods=['POST'])
def greet():
    # Receive the name from the submitted form and render the greeting
    name = request.form.get('name', '').strip() or 'Guest'
    return render_template('greeting.html', user_name=name)


if __name__ == '__main__':
    app.run(debug=True, port=5003)